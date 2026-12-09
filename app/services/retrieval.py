"""Query embedding + top-k similarity search."""

from app.services.embedding import EmbeddingService
from app.services.vector_store import RetrievedChunk, VectorStore


class Retriever:
    def __init__(
        self,
        embedder: EmbeddingService,
        vectors: VectorStore,
        top_k: int,
        min_score: float | None = None,
    ) -> None:
        self._embedder = embedder
        self._vectors = vectors
        self._top_k = top_k
        self._min_score = min_score

    def search(self, query: str) -> list[RetrievedChunk]:
        # Same model/task as ingestion is essential: vectors must share one space.
        vector = self._embedder.embed_query(query)
        return self._vectors.search(vector, self._top_k, self._min_score)
