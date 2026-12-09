import json
from datetime import datetime
from zoneinfo import ZoneInfo

import fakeredis
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.models.booking import Booking
from app.schemas.booking import BookingState
from app.services.booking_service import BookingService
from app.services.booking_store import DraftStore

TZ = "Asia/Kathmandu"
NOW = datetime(2026, 12, 8, 10, 0, tzinfo=ZoneInfo(TZ))  # a Tuesday


class JsonLLM:
    """Returns queued extraction dicts, one per call."""

    def __init__(self, *outputs: dict[str, object] | str) -> None:
        self.queue = list(outputs)
        self.calls = 0

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False) -> str:
        self.calls += 1
        item = self.queue.pop(0)
        return item if isinstance(item, str) else json.dumps(item)


def ext(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "wants_booking": False, "cancel": False, "confirmation": "none",
        "name": None, "email": None, "interview_date": None, "interview_time": None,
    }  # fmt: skip
    return {**base, **kw}


@pytest.fixture
def db(session_factory: sessionmaker[Session]) -> Session:
    return session_factory()


def make(llm: JsonLLM, db: Session) -> tuple[BookingService, DraftStore]:
    drafts = DraftStore(fakeredis.FakeRedis(decode_responses=True), 600)
    return BookingService(llm, drafts, db, TZ, now=lambda: NOW), drafts  # type: ignore[arg-type]


def rows(db: Session) -> list[Booking]:
    return list(db.scalars(select(Booking)))


def test_full_multi_turn_booking_is_saved_once(db: Session) -> None:
    llm = JsonLLM(
        ext(wants_booking=True),
        ext(name="John Doe", email="John@Example.com"),
        ext(interview_date="2026-12-11", interview_time="15:00"),
        ext(confirmation="yes"),
    )
    svc, drafts = make(llm, db)

    t1 = svc.handle("s", "I want to book an interview")
    assert t1 and t1.status.missing_fields == ["name", "email", "date", "time"]

    t2 = svc.handle("s", "I'm John Doe, John@Example.com")
    assert t2 and t2.status.missing_fields == ["date", "time"]

    t3 = svc.handle("s", "next Friday at 3pm")
    assert t3 and t3.status.state is BookingState.AWAITING_CONFIRMATION
    assert "Friday, 11 December 2026" in t3.reply and "15:00" in t3.reply
    assert rows(db) == []  # nothing saved before confirmation

    t4 = svc.handle("s", "yes")
    assert t4 and t4.status.state is BookingState.SAVED and t4.status.booking_id
    saved = rows(db)
    assert len(saved) == 1
    assert (saved[0].name, saved[0].email) == ("John Doe", "john@example.com")
    assert drafts.get("s") is None


def test_invalid_email_is_rejected_and_asked_again(db: Session) -> None:
    svc, _ = make(JsonLLM(ext(wants_booking=True, name="Sam Lee", email="not-an-email")), db)
    turn = svc.handle("s", "book an interview, I'm Sam Lee, not-an-email")
    assert turn and "isn't a valid email" in turn.reply
    assert "email" in turn.status.missing_fields


def test_past_date_is_rejected(db: Session) -> None:
    svc, _ = make(JsonLLM(ext(wants_booking=True, interview_date="2026-12-01")), db)
    turn = svc.handle("s", "book an interview on Dec 1")
    assert turn and "in the past" in turn.reply and "date" in turn.status.missing_fields


def test_time_already_passed_today_is_rejected(db: Session) -> None:
    svc, _ = make(
        JsonLLM(ext(wants_booking=True, interview_date="2026-12-08", interview_time="09:00")), db
    )
    turn = svc.handle("s", "book an interview today 9am")
    assert turn and "already passed" in turn.reply and "time" in turn.status.missing_fields


def test_edit_before_confirmation_requires_reconfirmation(db: Session) -> None:
    llm = JsonLLM(
        ext(wants_booking=True, name="Ann Bee", email="ann@x.com",
            interview_date="2026-12-10", interview_time="10:00"),
        ext(interview_time="14:00", confirmation="yes"),  # edit + "yes" together
    )  # fmt: skip
    svc, _ = make(llm, db)
    svc.handle("s", "book interview ...")
    turn = svc.handle("s", "make it 2pm, yes")
    assert turn and turn.status.state is BookingState.AWAITING_CONFIRMATION
    assert "14:00" in turn.reply
    assert rows(db) == []  # a mixed edit+yes must NOT save


def test_cancel_clears_draft(db: Session) -> None:
    svc, drafts = make(JsonLLM(ext(wants_booking=True), ext(cancel=True)), db)
    svc.handle("s", "book an interview")
    turn = svc.handle("s", "never mind, cancel")
    assert turn and turn.status.state is BookingState.CANCELLED
    assert drafts.get("s") is None


def test_declining_summary_returns_to_collecting(db: Session) -> None:
    llm = JsonLLM(
        ext(wants_booking=True, name="Ann Bee", email="ann@x.com",
            interview_date="2026-12-10", interview_time="10:00"),
        ext(confirmation="no"),
    )  # fmt: skip
    svc, _ = make(llm, db)
    svc.handle("s", "book interview")
    turn = svc.handle("s", "no")
    assert turn and turn.status.state is BookingState.COLLECTING


def test_duplicate_slot_is_blocked_by_database(db: Session) -> None:
    full = ext(wants_booking=True, name="Ann Bee", email="ann@x.com",
               interview_date="2026-12-10", interview_time="10:00")  # fmt: skip
    llm = JsonLLM(full, ext(confirmation="yes"), full, ext(confirmation="yes"))
    svc, _ = make(llm, db)
    svc.handle("a", "book interview")
    assert svc.handle("a", "yes").status.state is BookingState.SAVED  # type: ignore[union-attr]
    svc.handle("b", "book interview")
    turn = svc.handle("b", "yes")
    assert turn and "already booked" in turn.reply
    assert len(rows(db)) == 1


def test_non_booking_message_makes_no_llm_call(db: Session) -> None:
    llm = JsonLLM()
    svc, _ = make(llm, db)
    assert svc.handle("s", "What is the refund policy?") is None
    assert llm.calls == 0


def test_keyword_but_not_booking_falls_through_to_rag(db: Session) -> None:
    svc, _ = make(JsonLLM(ext(wants_booking=False)), db)
    assert svc.handle("s", "What does the interview process involve?") is None


def test_off_topic_question_mid_booking_keeps_draft(db: Session) -> None:
    svc, drafts = make(JsonLLM(ext(wants_booking=True), ext()), db)
    svc.handle("s", "book an interview")
    assert svc.handle("s", "what is the refund policy?") is None
    assert drafts.get("s") is not None


def test_garbage_llm_output_asks_for_details(db: Session) -> None:
    svc, _ = make(JsonLLM("sorry, I cannot do JSON"), db)
    turn = svc.handle("s", "I'd like to book an interview")
    assert turn and turn.status.missing_fields == ["name", "email", "date", "time"]


def test_json_in_code_fence_is_accepted(db: Session) -> None:
    fenced = "```json\n" + json.dumps(ext(wants_booking=True, name="Zed Qi")) + "\n```"
    svc, _ = make(JsonLLM(fenced), db)
    turn = svc.handle("s", "book an interview")
    assert turn and turn.status.name == "Zed Qi"
