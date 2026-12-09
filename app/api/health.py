"""Liveness and readiness probes."""

import logging
from collections.abc import Callable

from fastapi import APIRouter, Response, status
from sqlalchemy import text

from app.core.dependencies import DbSession, QdrantDep, RedisClient
from app.schemas.health import LivenessResponse, ReadinessResponse, ServiceState

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Health"])


def _probe(name: str, check: Callable[[], object]) -> ServiceState:
    try:
        check()
    except Exception:
        logger.warning("Readiness probe failed: %s", name)
        return "down"
    return "up"


@router.get("/health", response_model=LivenessResponse)
def liveness() -> LivenessResponse:
    return LivenessResponse()


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness(
    response: Response,
    db: DbSession,
    redis: RedisClient,
    qdrant: QdrantDep,
) -> ReadinessResponse:
    postgres = _probe("postgres", lambda: db.execute(text("SELECT 1")))
    redis_state = _probe("redis", redis.ping)
    qdrant_state = _probe("qdrant", qdrant.get_collections)

    all_up = postgres == redis_state == qdrant_state == "up"
    if not all_up:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if all_up else "degraded",
        postgres=postgres,
        redis=redis_state,
        qdrant=qdrant_state,
    )
