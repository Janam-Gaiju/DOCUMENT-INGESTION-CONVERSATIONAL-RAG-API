"""LLM-assisted interview booking as an explicit state machine.

The LLM only *extracts* fields from the user's message. The backend validates
them, decides the next state, writes every reply, and performs the DB write.

    COLLECTING --(all 4 fields valid)--> AWAITING_CONFIRMATION --(yes)--> SAVED
         ^                                        |
         +------------(user edits / says no)------+      any state --(cancel)--> CANCELLED
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import ExternalServiceError
from app.models.booking import Booking
from app.schemas.booking import BookingDraft, BookingExtraction, BookingState, BookingStatus
from app.services.booking_store import DraftStore
from app.services.llm import LLMService
from app.services.prompts import EXTRACTION_SYSTEM, build_extraction_prompt

logger = logging.getLogger(__name__)

# Cheap gate so ordinary RAG questions never pay for an extraction call.
BOOKING_HINT = re.compile(r"\b(book|booking|schedule|interview|appointment|reserve)\w*", re.I)
_EMAIL: TypeAdapter[EmailStr] = TypeAdapter(EmailStr)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)

FIELD_PROMPTS = {
    "name": "your full name",
    "email": "your email address",
    "date": "the interview date",
    "time": "the interview time",
}


@dataclass(frozen=True)
class BookingTurn:
    reply: str
    status: BookingStatus


def _status(draft: BookingDraft, state: BookingState | None = None) -> BookingStatus:
    return BookingStatus(
        state=state or draft.state,
        name=draft.name,
        email=draft.email,
        interview_date=draft.interview_date,
        interview_time=draft.interview_time,
        missing_fields=draft.missing(),
    )


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" and {items[-1]}"


class BookingService:
    def __init__(
        self,
        llm: LLMService,
        drafts: DraftStore,
        db: Session,
        timezone: str,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._llm = llm
        self._drafts = drafts
        self._db = db
        self._tz = ZoneInfo(timezone)
        self._now = now or (lambda: datetime.now(self._tz))

    def has_active_draft(self, session_id: str) -> bool:
        return self._drafts.get(session_id) is not None

    def handle(self, session_id: str, message: str) -> BookingTurn | None:
        """Return a booking reply, or None if this message is not part of a booking."""
        draft = self._drafts.get(session_id)
        if draft is None and not BOOKING_HINT.search(message):
            return None

        extraction = self._extract(message, draft)
        if draft is None:
            if not extraction.wants_booking:
                return None
            draft = BookingDraft()
        elif not (
            extraction.wants_booking
            or extraction.cancel
            or extraction.has_details()
            or extraction.confirmation != "none"
        ):
            return None  # off-topic question mid-booking: let RAG answer, keep the draft

        if extraction.cancel:
            self._drafts.delete(session_id)
            return BookingTurn(
                "Okay, I've cancelled the interview booking.",
                BookingStatus(state=BookingState.CANCELLED),
            )

        changed, errors = self._apply(draft, extraction)

        if draft.state is BookingState.AWAITING_CONFIRMATION and not changed and not errors:
            if extraction.confirmation == "yes":
                return self._save(session_id, draft)
            if extraction.confirmation == "no":
                draft.state = BookingState.COLLECTING
                self._drafts.save(session_id, draft)
                return BookingTurn(
                    "No problem. What would you like to change (name, email, date or time)?",
                    _status(draft),
                )
        return self._advance(session_id, draft, errors)

    # ---- extraction -------------------------------------------------------------------

    def _extract(self, message: str, draft: BookingDraft | None) -> BookingExtraction:
        now = self._now()
        prompt = build_extraction_prompt(
            message=message,
            draft_json=draft.model_dump_json() if draft else "{}",
            stage=draft.state.value if draft else "not started",
            today=now.date().isoformat(),
            weekday=now.strftime("%A"),
            timezone=str(self._tz),
        )
        raw = self._llm.generate(prompt, system=EXTRACTION_SYSTEM, json_mode=True)
        try:
            return BookingExtraction.model_validate_json(_FENCE.sub("", raw.strip()))
        except ValidationError:
            logger.warning("Unparseable extraction output; asking user for details instead")
            return BookingExtraction(wants_booking=True)

    # ---- validation (never trust the LLM) -----------------------------------------------

    def _apply(self, draft: BookingDraft, ext: BookingExtraction) -> tuple[bool, list[str]]:
        errors: list[str] = []
        before = draft.model_dump()
        now = self._now()

        if ext.name:
            name = " ".join(ext.name.split())
            if 2 <= len(name) <= 100:
                draft.name = name
            else:
                errors.append("That name doesn't look valid.")

        if ext.email:
            try:
                draft.email = str(_EMAIL.validate_python(ext.email.strip())).lower()
            except ValidationError:
                errors.append(f"'{ext.email}' isn't a valid email address.")

        if ext.interview_date:
            try:
                parsed = date.fromisoformat(ext.interview_date)
            except ValueError:
                errors.append("I couldn't understand that date.")
            else:
                if parsed < now.date():
                    errors.append("That date is in the past. Please choose a future date.")
                else:
                    draft.interview_date = parsed

        if ext.interview_time:
            try:
                draft.interview_time = time.fromisoformat(ext.interview_time)
            except ValueError:
                errors.append("I couldn't understand that time.")

        if (
            draft.interview_date == now.date()
            and draft.interview_time is not None
            and draft.interview_time <= now.time().replace(tzinfo=None)
        ):
            errors.append("That time has already passed today. Please choose a later time.")
            draft.interview_time = None

        return draft.model_dump() != before, errors

    # ---- transitions ----------------------------------------------------------------------

    def _advance(self, session_id: str, draft: BookingDraft, errors: list[str]) -> BookingTurn:
        prefix = " ".join(errors) + " " if errors else ""
        missing = draft.missing()
        if missing:
            draft.state = BookingState.COLLECTING
            self._drafts.save(session_id, draft)
            asks = _join([FIELD_PROMPTS[m] for m in missing])
            return BookingTurn(
                f"{prefix}Happy to book your interview. Please share {asks}.", _status(draft)
            )
        draft.state = BookingState.AWAITING_CONFIRMATION
        self._drafts.save(session_id, draft)
        assert draft.interview_date and draft.interview_time  # guaranteed by missing()
        reply = (
            f"{prefix}Please confirm your interview booking:\n"
            f"- Name: {draft.name}\n"
            f"- Email: {draft.email}\n"
            f"- Date: {draft.interview_date.strftime('%A, %d %B %Y')}\n"
            f"- Time: {draft.interview_time.strftime('%H:%M')}\n"
            "Reply 'yes' to confirm, or tell me what to change."
        )
        return BookingTurn(reply, _status(draft))

    def _save(self, session_id: str, draft: BookingDraft) -> BookingTurn:
        assert draft.name and draft.email and draft.interview_date and draft.interview_time
        booking = Booking(
            session_id=session_id,
            name=draft.name,
            email=draft.email,
            interview_date=draft.interview_date,
            interview_time=draft.interview_time,
        )
        try:
            self._db.add(booking)
            self._db.commit()
        except IntegrityError:
            self._db.rollback()
            draft.state = BookingState.COLLECTING
            draft.interview_time = None
            self._drafts.save(session_id, draft)
            return BookingTurn(
                f"That slot is already booked for {draft.email}. "
                "Please choose a different time or date.",
                _status(draft),
            )
        except SQLAlchemyError as exc:
            self._db.rollback()
            logger.exception("Booking insert failed")
            raise ExternalServiceError("Could not save the booking. Please try again.") from exc

        self._drafts.delete(session_id)
        status = _status(draft, BookingState.SAVED)
        status.booking_id = booking.id
        return BookingTurn(
            f"Your interview is booked, {draft.name}! "
            f"{draft.interview_date.strftime('%A, %d %B %Y')} at "
            f"{draft.interview_time.strftime('%H:%M')}. Reference: {str(booking.id)[:8]}.",
            status,
        )
