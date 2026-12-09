"""LLM provider abstraction (Gemini)."""

import logging
from typing import Protocol

from google import genai
from google.genai import types

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError, RateLimitError
from app.core.retry import is_rate_limited, rate_limit_message, retry_transient

logger = logging.getLogger(__name__)


class LLMService(Protocol):
    def generate(
        self, prompt: str, *, system: str | None = None, json_mode: bool = False
    ) -> str: ...


class GeminiLLMService:
    def __init__(self, settings: Settings) -> None:
        self._model = settings.gemini_model
        self._attempts = settings.llm_max_attempts
        self._base_delay = settings.llm_retry_base_delay
        self._max_delay = settings.llm_retry_max_delay
        self._client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(timeout=settings.llm_timeout_seconds * 1000),
        )

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False) -> str:
        try:
            response = retry_transient(
                lambda: self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=0.2,
                        response_mime_type="application/json" if json_mode else None,
                    ),
                ),
                attempts=self._attempts,
                base_delay=self._base_delay,
                max_delay=self._max_delay,
            )
        except Exception as exc:
            if is_rate_limited(exc):
                logger.warning("LLM quota exhausted")
                raise RateLimitError(rate_limit_message(exc, "language model")) from exc
            logger.exception("LLM request failed")
            raise ExternalServiceError("The language model is unavailable.") from exc
        text = (response.text or "").strip()
        if not text:
            raise ExternalServiceError("The language model returned an empty response.")
        return text


def build_llm_service(settings: Settings) -> LLMService:
    return GeminiLLMService(settings)
