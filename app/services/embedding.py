"""Embedding providers behind a common interface."""

import functools
import logging
import math
from typing import Protocol

from google import genai
from google.genai import types

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError, RateLimitError
from app.core.rate_limit import RateLimiter
from app.core.retry import is_rate_limited, rate_limit_message, retry_transient

logger = logging.getLogger(__name__)


class EmbeddingService(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class GeminiEmbeddingService:
    """Gemini embeddings (truncated dimensions must be re-normalised for cosine)."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self._dimension = settings.embedding_dimension
        rpm = settings.embedding_requests_per_minute
        self._batch_size = (
            min(settings.embedding_batch_size, rpm) if rpm > 0 else settings.embedding_batch_size
        )
        self._limiter = RateLimiter(rpm)
        self._attempts = settings.llm_max_attempts
        self._base_delay = settings.llm_retry_base_delay
        self._max_delay = settings.llm_retry_max_delay
        self._client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())

    def _call(self, batch: list[str], task_type: str) -> types.EmbedContentResponse:
        return self._client.models.embed_content(
            model=self.model_name,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=self._dimension
            ),
        )

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        try:
            for i in range(0, len(texts), self._batch_size):
                batch = texts[i : i + self._batch_size]
                self._limiter.acquire(len(batch))
                response = retry_transient(
                    functools.partial(self._call, batch, task_type),
                    attempts=self._attempts,
                    base_delay=self._base_delay,
                    max_delay=self._max_delay,
                )
                for emb in response.embeddings or []:
                    vectors.append(_normalize(list(emb.values or [])))
        except Exception as exc:
            if is_rate_limited(exc):
                logger.warning("Gemini embedding quota exhausted (free-tier limit?)")
                raise RateLimitError(rate_limit_message(exc, "embedding provider")) from exc
            logger.exception("Gemini embedding request failed")
            raise ExternalServiceError("Embedding provider is unavailable.") from exc
        if len(vectors) != len(texts) or any(len(v) != self._dimension for v in vectors):
            raise ExternalServiceError("Embedding provider returned unexpected output.")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class LocalEmbeddingService:
    """sentence-transformers (install separately: pip install sentence-transformers)."""

    def __init__(self, settings: Settings) -> None:
        from sentence_transformers import SentenceTransformer  # heavy, imported lazily

        self.model_name = settings.embedding_model
        self._dimension = settings.embedding_dimension
        self._model = SentenceTransformer(settings.embedding_model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True).tolist()
        if vectors and len(vectors[0]) != self._dimension:
            raise ExternalServiceError("Embedding dimension does not match configuration.")
        return [list(map(float, v)) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embedding_service(settings: Settings) -> EmbeddingService:
    if settings.embedding_provider == "local":
        return LocalEmbeddingService(settings)
    return GeminiEmbeddingService(settings)
