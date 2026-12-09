"""Schemas for the interview-booking workflow."""

import enum
import uuid
from datetime import date, time
from typing import Literal

from pydantic import BaseModel


class BookingState(enum.StrEnum):
    COLLECTING = "collecting"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    SAVED = "saved"
    CANCELLED = "cancelled"


class BookingExtraction(BaseModel):
    """What the LLM returns for one user message. Untrusted: the backend re-validates it."""

    wants_booking: bool = False
    cancel: bool = False
    confirmation: Literal["yes", "no", "none"] = "none"
    name: str | None = None
    email: str | None = None
    interview_date: str | None = None  # ISO YYYY-MM-DD, resolved by the LLM
    interview_time: str | None = None  # 24h HH:MM

    def has_details(self) -> bool:
        return any((self.name, self.email, self.interview_date, self.interview_time))


class BookingDraft(BaseModel):
    """In-progress booking kept in Redis (``booking:{session_id}``)."""

    state: BookingState = BookingState.COLLECTING
    name: str | None = None
    email: str | None = None
    interview_date: date | None = None
    interview_time: time | None = None

    def missing(self) -> list[str]:
        labels = (
            ("name", self.name),
            ("email", self.email),
            ("date", self.interview_date),
            ("time", self.interview_time),
        )
        return [label for label, value in labels if value is None]


class BookingStatus(BaseModel):
    """Booking progress returned to the client alongside the chat reply."""

    state: BookingState
    name: str | None = None
    email: str | None = None
    interview_date: date | None = None
    interview_time: time | None = None
    missing_fields: list[str] = []
    booking_id: uuid.UUID | None = None
