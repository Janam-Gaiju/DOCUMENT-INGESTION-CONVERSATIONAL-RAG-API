from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.dependencies import get_db


def test_liveness(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "healthy"}


def test_readiness_all_up(client: TestClient) -> None:
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "postgres": "up", "redis": "up", "qdrant": "up"}


def test_readiness_degraded_when_redis_down(
    client: TestClient, app: FastAPI, fake_deps: dict[str, MagicMock]
) -> None:
    app.dependency_overrides[get_db] = lambda: MagicMock()
    fake_deps["redis"].ping.side_effect = ConnectionError("boom")
    resp = client.get("/health/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["redis"] == "down"
    assert body["postgres"] == "up"
