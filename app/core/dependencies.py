"""FastAPI dependency providers. Infrastructure lives on ``app.state``.

Routes use the ``DbSession`` / ``RedisClient`` / ``QdrantDep`` aliases so
signatures stay short and fully typed.
"""

from collections.abc import Iterator
from typing import Annotated, cast

from fastapi import Depends, Request
from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import ExternalServiceError
from app.services.booking_service import BookingService
from app.services.booking_store import DraftStore
from app.services.chat_service import ChatService
from app.services.embedding import EmbeddingService
from app.services.llm import LLMService
from app.services.memory import ChatMemory
from app.services.rag_service import RagService
from app.services.retrieval import Retriever
from app.services.vector_store import VectorStore


def get_db(request: Request) -> Iterator[Session]:
    factory = cast("sessionmaker[Session]", request.app.state.session_factory)
    with factory() as session:
        yield session


def get_redis(request: Request) -> Redis:
    return cast(Redis, request.app.state.redis)


def get_qdrant(request: Request) -> QdrantClient:
    return cast(QdrantClient, request.app.state.qdrant)


def get_embedder(request: Request) -> EmbeddingService:
    embedder = cast("EmbeddingService | None", request.app.state.embedder)
    if embedder is None:
        raise ExternalServiceError("Embedding provider is not configured.")
    return embedder


def get_vector_store(
    qdrant: Annotated[QdrantClient, Depends(get_qdrant)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> VectorStore:
    return VectorStore(qdrant, settings.qdrant_collection)


def get_llm(request: Request) -> LLMService:
    llm = cast("LLMService | None", request.app.state.llm)
    if llm is None:
        raise ExternalServiceError("Language model is not configured.")
    return llm


def get_memory(
    redis: Annotated[Redis, Depends(get_redis)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatMemory:
    return ChatMemory(redis, settings.session_ttl_seconds, settings.chat_max_stored_messages)


def get_rag_service(
    llm: Annotated[LLMService, Depends(get_llm)],
    embedder: Annotated[EmbeddingService, Depends(get_embedder)],
    vectors: Annotated[VectorStore, Depends(get_vector_store)],
    memory: Annotated[ChatMemory, Depends(get_memory)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RagService:
    retriever = Retriever(embedder, vectors, settings.retrieval_top_k, settings.retrieval_min_score)
    return RagService(
        llm, retriever, memory, settings.chat_history_limit, settings.max_context_chars
    )


def get_draft_store(
    redis: Annotated[Redis, Depends(get_redis)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DraftStore:
    return DraftStore(redis, settings.booking_draft_ttl_seconds)


def get_booking_service(
    llm: Annotated[LLMService, Depends(get_llm)],
    drafts: Annotated[DraftStore, Depends(get_draft_store)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> BookingService:
    return BookingService(llm, drafts, db, settings.booking_timezone)


def get_chat_service(
    rag: Annotated[RagService, Depends(get_rag_service)],
    booking: Annotated[BookingService, Depends(get_booking_service)],
    memory: Annotated[ChatMemory, Depends(get_memory)],
) -> ChatService:
    return ChatService(rag, booking, memory)


DbSession = Annotated[Session, Depends(get_db)]
RedisClient = Annotated[Redis, Depends(get_redis)]
QdrantDep = Annotated[QdrantClient, Depends(get_qdrant)]
AppSettings = Annotated[Settings, Depends(get_settings)]
Embedder = Annotated[EmbeddingService, Depends(get_embedder)]
Vectors = Annotated[VectorStore, Depends(get_vector_store)]
Memory = Annotated[ChatMemory, Depends(get_memory)]
Rag = Annotated[RagService, Depends(get_rag_service)]
Chat = Annotated[ChatService, Depends(get_chat_service)]
