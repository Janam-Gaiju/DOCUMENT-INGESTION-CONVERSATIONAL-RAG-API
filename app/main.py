"""Application factory and lifespan wiring."""

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import models  # noqa: F401  (registers tables on Base.metadata)
from app.api import chat, health, ingestion
from app.core.clients import create_qdrant_client, create_redis_client, ensure_collection
from app.core.config import Settings, get_settings
from app.core.database import Base, create_db_engine, create_session_factory
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.services.embedding import build_embedding_service
from app.services.llm import build_llm_service

logger = logging.getLogger(__name__)


def _startup_task(
    name: str, task: Callable[[], object], attempts: int = 5, delay: float = 2.0
) -> None:
    """Run an infra init step, retrying while dependencies (e.g. in Docker) come up."""
    for attempt in range(1, attempts + 1):
        try:
            task()
            return
        except Exception:
            if attempt == attempts:
                logger.exception("Startup step '%s' failed; /health/ready will report it", name)
                return
            logger.info("Waiting for %s (attempt %d/%d)", name, attempt, attempts)
            time.sleep(delay)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg.log_level)
        engine = create_db_engine(cfg.database_url)
        app.state.session_factory = create_session_factory(engine)
        app.state.redis = create_redis_client(cfg)
        app.state.qdrant = create_qdrant_client(cfg)
        try:
            app.state.llm = build_llm_service(cfg)
        except Exception:
            logger.exception("LLM service could not be initialised")
            app.state.llm = None
        try:
            app.state.embedder = build_embedding_service(cfg)
        except Exception:
            logger.exception("Embedding service could not be initialised")
            app.state.embedder = None

        # Startup is tolerant: /health/ready reports what is down instead of crashing.
        _startup_task("postgres tables", lambda: Base.metadata.create_all(engine))
        _startup_task("qdrant collection", lambda: ensure_collection(app.state.qdrant, cfg))

        logger.info("Application started (%s)", cfg.environment)
        yield
        app.state.redis.close()
        app.state.qdrant.close()
        engine.dispose()

    app = FastAPI(
        title=cfg.app_name,
        description="Document ingestion, custom RAG chat and interview booking backend.",
        version="1.0.0",
        lifespan=lifespan,
    )
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(ingestion.router, prefix="/api/v1/documents", tags=["Document Ingestion"])
    app.include_router(chat.router, prefix="/api/v1", tags=["Conversational RAG"])
    return app


app = create_app()
