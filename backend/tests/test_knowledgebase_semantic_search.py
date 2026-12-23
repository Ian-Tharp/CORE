"""Semantic search fails closed when retrieval cannot embed."""

from __future__ import annotations

from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.auth import require_api_key
from app.controllers import knowledgebase


def _client(monkeypatch) -> TestClient:
    app = FastAPI()
    app.dependency_overrides[require_api_key] = lambda: "test"
    app.include_router(knowledgebase.router)
    return TestClient(app)


def test_semantic_search_returns_empty_when_retrieval_raises(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.svc,
        "retrieve_context",
        AsyncMock(side_effect=ConnectionError("embeddings down")),
    )
    client = _client(monkeypatch)

    resp = client.post(
        "/knowledgebase/semantic-search", json={"query": "core loop", "limit": 3}
    )

    assert resp.status_code == 200
    assert resp.json() == []


def test_semantic_search_returns_empty_when_no_chunks(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.svc,
        "retrieve_context",
        AsyncMock(return_value={"chunks": [], "doc_ids": []}),
    )
    client = _client(monkeypatch)

    resp = client.post(
        "/knowledgebase/semantic-search", json={"query": "core loop", "limit": 3}
    )

    assert resp.status_code == 200
    assert resp.json() == []


def test_stats_counts_chunk_embeddings(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "list_documents",
        AsyncMock(
            return_value=[
                {"size": 10, "chunk_count": 17, "status": "ready"},
                {"size": 5, "chunk_count": 3, "status": "processing"},
            ]
        ),
    )
    client = _client(monkeypatch)

    resp = client.get("/knowledgebase/stats")

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["totalFiles"] == 2
    assert payload["totalEmbeddings"] == 20
    assert payload["processingQueue"] == 1


def test_stats_returns_503_when_documents_cannot_be_listed(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "list_documents",
        AsyncMock(side_effect=RuntimeError("db down")),
    )
    client = _client(monkeypatch)

    resp = client.get("/knowledgebase/stats")

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Knowledge stats unavailable"


def test_list_files_returns_503_when_documents_cannot_be_listed(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "list_documents",
        AsyncMock(side_effect=RuntimeError("db down")),
    )
    client = _client(monkeypatch)

    resp = client.get("/knowledgebase/files")

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Knowledge files unavailable"


def test_activity_returns_503_when_activity_cannot_be_listed(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "list_recent_activity",
        AsyncMock(side_effect=RuntimeError("db down")),
    )
    client = _client(monkeypatch)

    resp = client.get("/knowledgebase/activity")

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Knowledge activity unavailable"


def test_process_file_returns_503_when_embeddings_unavailable(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "get_document",
        AsyncMock(
            return_value={
                "storage_path": "missing.md",
                "original_name": "missing.md",
                "mime_type": "text/markdown",
                "description": None,
            }
        ),
    )
    monkeypatch.setattr(
        knowledgebase.svc,
        "reprocess_document",
        AsyncMock(side_effect=RuntimeError("Embeddings unavailable")),
    )
    client = _client(monkeypatch)

    resp = client.post("/knowledgebase/files/doc-1/process")

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Embeddings unavailable"


def test_process_file_returns_503_when_document_text_unavailable(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "get_document",
        AsyncMock(
            return_value={
                "storage_path": "missing.md",
                "original_name": "missing.md",
                "mime_type": "text/markdown",
                "description": None,
            }
        ),
    )
    monkeypatch.setattr(
        knowledgebase.svc,
        "reprocess_document",
        AsyncMock(side_effect=RuntimeError("Document text unavailable")),
    )
    client = _client(monkeypatch)

    resp = client.post("/knowledgebase/files/doc-1/process")

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Document text unavailable"


def test_reextract_title_returns_503_when_document_text_unavailable(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "get_document",
        AsyncMock(
            return_value={
                "storage_path": "missing.md",
                "mime_type": "text/markdown",
            }
        ),
    )
    monkeypatch.setattr(
        knowledgebase.svc,
        "reextract_title_for_document",
        AsyncMock(side_effect=RuntimeError("Document text unavailable")),
    )
    update = AsyncMock()
    monkeypatch.setattr(
        knowledgebase.repo, "update_document_title_and_description", update
    )
    client = _client(monkeypatch)

    resp = client.post("/knowledgebase/files/doc-1/reextract-title")

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Document text unavailable"
    update.assert_not_called()


def test_upload_returns_503_when_embeddings_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(
        knowledgebase.repo,
        "get_document_by_hash",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        knowledgebase.svc,
        "process_uploaded_file",
        AsyncMock(side_effect=RuntimeError("Embeddings unavailable")),
    )
    client = _client(monkeypatch)
    upload = tmp_path / "note.md"
    upload.write_text("# Slice note\n", encoding="utf-8")

    with upload.open("rb") as handle:
        resp = client.post(
            "/knowledgebase/upload",
            files={"file": ("note.md", handle, "text/markdown")},
            data={"data": '{"processImmediately": true}'},
        )

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Embeddings unavailable"


def test_list_file_embeddings_returns_stored_chunks(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "get_document",
        AsyncMock(return_value={"id": "doc-1", "embedding_model": "nomic-embed-text"}),
    )
    monkeypatch.setattr(
        knowledgebase.repo,
        "list_chunks_for_document",
        AsyncMock(
            return_value=[
                {
                    "id": "chunk-1",
                    "document_id": "doc-1",
                    "chunk_index": 0,
                    "text": "# Light Sleep",
                    "embedding_model": "nomic-embed-text",
                    "embedding_dimensions": 768,
                }
            ]
        ),
    )
    client = _client(monkeypatch)

    resp = client.get("/knowledgebase/files/doc-1/embeddings")

    assert resp.status_code == 200
    payload = resp.json()
    assert len(payload) == 1
    assert payload[0]["chunkText"] == "# Light Sleep"
    assert payload[0]["chunkIndex"] == 0


def test_file_embedding_stats_count_stored_chunks(monkeypatch):
    monkeypatch.setattr(
        knowledgebase.repo,
        "get_document",
        AsyncMock(
            return_value={
                "id": "doc-1",
                "embedding_model": "nomic-embed-text",
                "embedding_dimensions": 768,
                "last_modified": "2026-06-19T09:04:00",
            }
        ),
    )
    monkeypatch.setattr(
        knowledgebase.repo,
        "list_chunks_for_document",
        AsyncMock(
            return_value=[
                {
                    "text": "abcd",
                    "embedding_model": "nomic-embed-text",
                    "embedding_dimensions": 768,
                },
                {
                    "text": "efghijkl",
                    "embedding_model": "nomic-embed-text",
                    "embedding_dimensions": 768,
                },
            ]
        ),
    )
    client = _client(monkeypatch)

    resp = client.get("/knowledgebase/files/doc-1/embeddings/stats")

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["totalChunks"] == 2
    assert payload["avgChunkSize"] == 6
