"""Redis store for in-progress booking drafts (one per chat session)."""

import logging

from pydantic import ValidationError
from redis import Redis
from redis.exceptions import RedisError

from app.core.exceptions import ExternalServiceError
from app.schemas.booking import BookingDraft

logger = logging.getLogger(__name__)


class DraftStore:
    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"booking:{session_id}"

    def get(self, session_id: str) -> BookingDraft | None:
        try:
            raw = self._redis.get(self._key(session_id))
        except RedisError as exc:
            logger.exception("Redis read failed")
            raise ExternalServiceError("Booking state is unavailable.") from exc
        if not raw:
            return None
        try:
            return BookingDraft.model_validate_json(raw)
        except ValidationError:
            logger.warning("Discarding corrupt booking draft for %s", session_id)
            return None

    def save(self, session_id: str, draft: BookingDraft) -> None:
        try:
            self._redis.set(self._key(session_id), draft.model_dump_json(), ex=self._ttl)
        except RedisError as exc:
            logger.exception("Redis write failed")
            raise ExternalServiceError("Booking state is unavailable.") from exc

    def delete(self, session_id: str) -> None:
        try:
            self._redis.delete(self._key(session_id))
        except RedisError as exc:
            raise ExternalServiceError("Booking state is unavailable.") from exc
