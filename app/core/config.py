"""Typed application settings loaded from environment variables / .env."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration. Every value can be overridden via environment."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "PalmMind Conversational RAG API"
    environment: str = "development"
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg://palmmind:palmmind@localhost:5433/palmmind_db"

    redis_url: str = "redis://localhost:6379/0"
    session_ttl_seconds: int = Field(default=86_400, gt=0)
    chat_history_limit: int = Field(default=10, gt=0)

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "document_chunks"
    qdrant_api_key: SecretStr = SecretStr("")

    # "gemini" (hosted API, light install) or "local" (sentence-transformers).
    embedding_provider: Literal["gemini", "local"] = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = Field(default=768, gt=0)
    embedding_batch_size: int = Field(default=64, gt=0, le=100)
    embedding_requests_per_minute: int = Field(default=90, ge=0)

    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: int = Field(default=30, gt=0)
    llm_max_attempts: int = Field(default=3, ge=1, le=6)
    llm_retry_base_delay: float = Field(default=1.0, ge=0)
    llm_retry_max_delay: float = Field(default=65.0, gt=0)

    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_min_score: float | None = None
    max_context_chars: int = Field(default=6000, gt=0)
    chat_max_stored_messages: int = Field(default=50, gt=0)

    booking_timezone: str = "Asia/Kathmandu"
    booking_draft_ttl_seconds: int = Field(default=3600, gt=0)

    max_upload_mb: int = Field(default=10, gt=0)
    max_chunks_per_document: int = Field(default=400, gt=0)
    default_chunk_size: int = Field(default=500, gt=0)
    default_chunk_overlap: int = Field(default=100, ge=0)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (override in tests via dependency_overrides)."""
    return Settings()
