"""Factories and startup helpers for external infrastructure clients."""

import logging

from qdrant_client import QdrantClient, models
from redis import Redis

from app.core.config import Settings

logger = logging.getLogger(__name__)


def create_redis_client(settings: Settings) -> Redis:
    return Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    )


def create_qdrant_client(settings: Settings) -> QdrantClient:
    api_key = settings.qdrant_api_key.get_secret_value() or None
    return QdrantClient(url=settings.qdrant_url, api_key=api_key, timeout=10)


def ensure_collection(client: QdrantClient, settings: Settings) -> None:
    """Create the vector collection if missing, sized to the embedding model.

    If it already exists with a different dimension, fail loudly instead of
    letting every later upsert error out.
    """
    name = settings.qdrant_collection
    if client.collection_exists(name):
        vectors = client.get_collection(name).config.params.vectors
        if (
            isinstance(vectors, models.VectorParams)
            and vectors.size != settings.embedding_dimension
        ):
            logger.error(
                "Collection '%s' has dim=%d but EMBEDDING_DIMENSION=%d. "
                "Delete the collection or fix the setting.",
                name,
                vectors.size,
                settings.embedding_dimension,
            )
        return
    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(
            size=settings.embedding_dimension,
            distance=models.Distance.COSINE,
        ),
    )
    client.create_payload_index(
        collection_name=name,
        field_name="document_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    logger.info("Created Qdrant collection '%s' (dim=%d)", name, settings.embedding_dimension)
