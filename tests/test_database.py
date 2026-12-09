from typing import Any

import pytest

from app.core import database


def test_postgres_engine_gets_connect_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(database, "create_engine", lambda url, **kw: captured.update(kw))
    database.create_db_engine("postgresql+psycopg://u:p@localhost:5432/db")
    assert captured["connect_args"] == {"connect_timeout": 3}


def test_non_postgres_url_gets_no_postgres_args(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(database, "create_engine", lambda url, **kw: captured.update(kw))
    database.create_db_engine("sqlite://")
    assert captured["connect_args"] == {}
