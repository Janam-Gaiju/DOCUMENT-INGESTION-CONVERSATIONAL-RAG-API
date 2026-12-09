import hashlib
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base
from app.core.dependencies import get_db, get_embedder, get_qdrant, get_redis
from app.main import create_app

DIM = 8


class FakeEmbedder:
    """Deterministic embedder: no network, no model download."""

    model_name = "fake-embedder"

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255 for b in digest[:DIM]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture
def fake_deps() -> dict[str, MagicMock]:
    return {"db": MagicMock(), "redis": MagicMock(), "qdrant": MagicMock()}


@pytest.fixture
def session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


@pytest.fixture
def app(fake_deps: dict[str, MagicMock], session_factory: sessionmaker[Session]) -> FastAPI:
    application = create_app()

    def _db() -> Iterator[Session]:
        with session_factory() as session:
            yield session

    application.dependency_overrides[get_db] = _db
    application.dependency_overrides[get_redis] = lambda: fake_deps["redis"]
    application.dependency_overrides[get_qdrant] = lambda: fake_deps["qdrant"]
    application.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    # No context manager -> lifespan (real infra connections) is not run in unit tests.
    return TestClient(app)
