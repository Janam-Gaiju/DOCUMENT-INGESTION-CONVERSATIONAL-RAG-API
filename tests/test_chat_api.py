import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import fakeredis
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.dependencies import get_llm, get_redis
from app.services.prompts import NOT_FOUND_MESSAGE

DOC_ID = str(uuid.uuid4())


class FakeLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.prompts.append(prompt)
        if "Follow-up question" in prompt:
            return "What is the refund period?"
        return "Refunds take 14 days. [1]"


def point(score: float = 0.88) -> SimpleNamespace:
    return SimpleNamespace(
        score=score,
        payload={
            "document_id": DOC_ID,
            "filename": "policy.pdf",
            "chunk_index": 3,
            "page_number": 2,
            "text": "Refunds are issued within 14 days.",
        },
    )


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def chat_client(
    app: FastAPI, llm: FakeLLM, fake_deps: dict[str, MagicMock]
) -> Iterator[TestClient]:
    redis = fakeredis.FakeRedis(decode_responses=True)
    app.dependency_overrides[get_redis] = lambda: redis
    app.dependency_overrides[get_llm] = lambda: llm
    fake_deps["qdrant"].query_points.return_value = SimpleNamespace(points=[point()])
    yield TestClient(app)


def ask(client: TestClient, message: str, session: str = "s1") -> dict:  # type: ignore[type-arg]
    resp = client.post("/api/v1/chat", json={"session_id": session, "message": message})
    assert resp.status_code == 200, resp.text
    return resp.json()  # type: ignore[no-any-return]


def test_chat_returns_answer_with_sources(chat_client: TestClient) -> None:
    body = ask(chat_client, "What is the refund policy?")
    assert body["intent"] == "rag"
    assert body["answer"].startswith("Refunds take 14 days")
    assert body["sources"][0]["filename"] == "policy.pdf"
    assert body["sources"][0]["page_number"] == 2


def test_multi_turn_history_is_stored_and_used(chat_client: TestClient, llm: FakeLLM) -> None:
    ask(chat_client, "What is the refund policy?")
    ask(chat_client, "how long does it take?")
    assert any("Follow-up question: how long does it take?" in p for p in llm.prompts)
    history = chat_client.get("/api/v1/chat/history/s1").json()["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]


def test_new_session_has_no_leakage(chat_client: TestClient) -> None:
    ask(chat_client, "What is the refund policy?", session="alice")
    assert chat_client.get("/api/v1/chat/history/bob").json()["messages"] == []


def test_clear_history(chat_client: TestClient) -> None:
    ask(chat_client, "hi there")
    assert chat_client.delete("/api/v1/chat/history/s1").status_code == 204
    assert chat_client.get("/api/v1/chat/history/s1").json()["messages"] == []


def test_no_documents_gives_not_found_without_fabrication(
    chat_client: TestClient, fake_deps: dict[str, MagicMock]
) -> None:
    fake_deps["qdrant"].query_points.return_value = SimpleNamespace(points=[])
    body = ask(chat_client, "anything?")
    assert body["answer"] == NOT_FOUND_MESSAGE and body["sources"] == []


def test_invalid_session_id_and_empty_message_rejected(chat_client: TestClient) -> None:
    bad_session = chat_client.post("/api/v1/chat", json={"session_id": "a:b", "message": "x"})
    empty = chat_client.post("/api/v1/chat", json={"session_id": "ok", "message": ""})
    assert bad_session.status_code == 422 and empty.status_code == 422


def test_redis_down_returns_clean_503(chat_client: TestClient, app: FastAPI) -> None:
    broken = MagicMock()
    broken.lrange.side_effect = RedisConnectionError("secret-host:6379 refused")
    app.dependency_overrides[get_redis] = lambda: broken
    resp = chat_client.post("/api/v1/chat", json={"session_id": "s1", "message": "hi"})
    assert resp.status_code == 503
    assert "secret-host" not in resp.text


class BookingLLM:
    """Scripted LLM: JSON for extraction calls, plain text otherwise."""

    def __init__(self, *extractions: dict[str, object]) -> None:
        self.queue = list(extractions)

    def generate(self, prompt: str, *, system: str | None = None, json_mode: bool = False) -> str:
        import json

        return json.dumps(self.queue.pop(0)) if json_mode else "ok"


def test_booking_through_chat_endpoint_persists_row(
    app: FastAPI, fake_deps: dict[str, MagicMock], session_factory: object
) -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)
    base: dict[str, object] = {
        "wants_booking": False, "cancel": False, "confirmation": "none",
        "name": None, "email": None, "interview_date": None, "interview_time": None,
    }  # fmt: skip
    llm = BookingLLM(
        {**base, "wants_booking": True, "name": "Ria Sen", "email": "ria@x.com",
         "interview_date": "2030-01-15", "interview_time": "11:30"},
        {**base, "confirmation": "yes"},
    )  # fmt: skip
    app.dependency_overrides[get_redis] = lambda: redis
    app.dependency_overrides[get_llm] = lambda: llm
    client = TestClient(app)

    first = client.post("/api/v1/chat", json={"session_id": "b1", "message": "Book an interview"})
    assert first.json()["intent"] == "booking"
    assert first.json()["booking"]["state"] == "awaiting_confirmation"

    done = client.post("/api/v1/chat", json={"session_id": "b1", "message": "yes"}).json()
    assert done["booking"]["state"] == "saved" and done["booking"]["booking_id"]

    from sqlalchemy import select

    from app.models.booking import Booking

    with session_factory() as db:  # type: ignore[operator]
        saved = list(db.scalars(select(Booking)))
    assert [(b.name, b.email) for b in saved] == [("Ria Sen", "ria@x.com")]
