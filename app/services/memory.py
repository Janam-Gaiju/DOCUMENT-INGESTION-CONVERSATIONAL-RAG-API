"""Redis-backed chat memory, isolated per session (key ``chat:{session_id}``)."""

import json
import logging

from pydantic import ValidationError
from redis import Redis
from redis.exceptions import RedisError

from app.core.exceptions import ExternalServiceError
from app.schemas.chat import ChatMessage

logger = logging.getLogger(__name__)


class ChatMemory:
    def __init__(self, redis: Redis, ttl_seconds: int, max_stored: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds
        self._max_stored = max_stored

    @staticmethod
    def _key(session_id: str) -> str:
        return f"chat:{session_id}"

    def append(self, session_id: str, messages: list[ChatMessage]) -> None:
        key = self._key(session_id)
        try:
            with self._redis.pipeline() as pipe:
                for message in messages:
                    pipe.rpush(key, message.model_dump_json())
                pipe.ltrim(key, -self._max_stored, -1)  # cap stored history
                pipe.expire(key, self._ttl)  # sliding TTL
                pipe.execute()
        except RedisError as exc:
            logger.exception("Redis write failed")
            raise ExternalServiceError("Chat memory is unavailable.") from exc

    def get_history(self, session_id: str, limit: int | None = None) -> list[ChatMessage]:
        start = -limit if limit else 0
        try:
            raw = self._redis.lrange(self._key(session_id), start, -1)
        except RedisError as exc:
            logger.exception("Redis read failed")
            raise ExternalServiceError("Chat memory is unavailable.") from exc
        messages: list[ChatMessage] = []
        for item in raw:
            try:
                messages.append(ChatMessage.model_validate(json.loads(item)))
            except (ValueError, ValidationError):
                logger.warning("Skipping malformed message in %s", self._key(session_id))
        return messages

    def clear(self, session_id: str) -> None:
        try:
            self._redis.delete(self._key(session_id))
        except RedisError as exc:
            raise ExternalServiceError("Chat memory is unavailable.") from exc
