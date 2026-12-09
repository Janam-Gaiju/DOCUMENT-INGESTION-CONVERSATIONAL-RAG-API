import uuid
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

TXT = ("Refunds are issued within 14 days. " * 30).encode()


def _upload(client: TestClient, name: str = "policy.txt", data: bytes = TXT, **form: str):  # type: ignore[no-untyped-def]
    return client.post(
        "/api/v1/documents/upload",
        files={"file": (name, data, "text/plain")},
        data=form,
    )


def test_upload_txt_fixed(client: TestClient, fake_deps: dict[str, MagicMock]) -> None:
    resp = _upload(client, chunking_strategy="fixed", chunk_size="200", chunk_overlap="40")
    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "completed"
    assert body["chunking_strategy"] == "fixed"
    assert body["chunk_count"] > 1
    assert len(body["chunk_preview"]) == 3
    points = fake_deps["qdrant"].upsert.call_args.kwargs["points"]
    assert len(points) == body["chunk_count"]
    assert points[0].payload["filename"] == "policy.txt"


def test_upload_recursive_default(client: TestClient) -> None:
    body = _upload(client).json()
    assert body["chunking_strategy"] == "recursive"
    assert all(c["length"] <= 500 for c in body["chunk_preview"])


def test_get_then_delete_document(client: TestClient, fake_deps: dict[str, MagicMock]) -> None:
    doc_id = _upload(client).json()["id"]
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 200
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 204
    fake_deps["qdrant"].delete.assert_called()
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404


def test_unknown_document_404(client: TestClient) -> None:
    assert client.get(f"/api/v1/documents/{uuid.uuid4()}").status_code == 404


def test_unsupported_type_415(client: TestClient) -> None:
    resp = _upload(client, name="a.docx")
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "unsupported_file_type"


def test_empty_file_422(client: TestClient) -> None:
    assert _upload(client, data=b"").status_code == 422


def test_invalid_overlap_400(client: TestClient) -> None:
    resp = _upload(client, chunk_size="100", chunk_overlap="100")
    assert resp.status_code == 400


def test_too_large_413(client: TestClient, app) -> None:  # type: ignore[no-untyped-def]
    from app.core.config import Settings, get_settings

    app.dependency_overrides[get_settings] = lambda: Settings(max_upload_mb=1)
    resp = _upload(client, data=b"a" * (1024 * 1024 + 10))
    assert resp.status_code == 413


def test_vector_failure_marks_failed_and_cleans_up(
    client: TestClient, fake_deps: dict[str, MagicMock]
) -> None:
    fake_deps["qdrant"].upsert.side_effect = RuntimeError("qdrant down")
    resp = _upload(client)
    assert resp.status_code == 503
    assert "qdrant down" not in resp.text  # no raw error leakage
    fake_deps["qdrant"].delete.assert_called()  # orphan cleanup attempted


def test_too_many_chunks_rejected_before_embedding(client: TestClient, app, fake_deps) -> None:  # type: ignore[no-untyped-def]
    from app.core.config import Settings, get_settings

    app.dependency_overrides[get_settings] = lambda: Settings(max_chunks_per_document=2)
    resp = _upload(client, chunking_strategy="fixed", chunk_size="100", chunk_overlap="10")
    assert resp.status_code == 413
    assert "chunk_size" in resp.json()["error"]["message"]
    fake_deps["qdrant"].upsert.assert_not_called()  # no quota spent
