"""GET doors must honor CORE_AUTH_DISABLED the same way POST /engine/run does."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.models.core_state import COREState


@pytest.fixture
def engine_app(monkeypatch):
    from app.controllers import engine

    monkeypatch.setattr(engine, "_active_runs", {})
    mock_repo = MagicMock()
    mock_repo.get_run = AsyncMock(return_value=None)
    monkeypatch.setattr(engine, "run_repository", mock_repo)
    app = FastAPI()
    app.include_router(engine.router)
    return app, engine


@pytest.fixture
def kb_app():
    from app.controllers.knowledgebase import router

    app = FastAPI()
    app.include_router(router)
    return app


def test_require_api_key_allows_missing_key_when_auth_disabled(monkeypatch):
    import asyncio

    from app.auth import require_api_key

    monkeypatch.setenv("CORE_AUTH_DISABLED", "true")
    result = asyncio.run(require_api_key(None))
    assert result


def test_require_api_key_still_rejects_missing_key_when_auth_enabled(monkeypatch):
    import asyncio

    from fastapi import HTTPException

    from app.auth import require_api_key

    monkeypatch.delenv("CORE_AUTH_DISABLED", raising=False)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(require_api_key(None))
    assert exc.value.status_code == 401


def test_get_run_without_key_when_auth_disabled(monkeypatch, engine_app):
    app, engine = engine_app
    monkeypatch.setenv("CORE_AUTH_DISABLED", "true")
    state = COREState(user_input="hello")
    engine._active_runs[state.run_id] = state

    with TestClient(app) as client:
        resp = client.get(f"/engine/runs/{state.run_id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"] == state.run_id
    assert "pass_packet" in body


def test_get_run_without_key_when_auth_enabled(monkeypatch, engine_app):
    app, engine = engine_app
    monkeypatch.delenv("CORE_AUTH_DISABLED", raising=False)
    state = COREState(user_input="hello")
    engine._active_runs[state.run_id] = state

    with TestClient(app) as client:
        resp = client.get(f"/engine/runs/{state.run_id}")

    assert resp.status_code == 401


def test_tool_inventory_without_key_when_auth_disabled(monkeypatch, kb_app):
    monkeypatch.setenv("CORE_AUTH_DISABLED", "true")
    with TestClient(kb_app) as client:
        resp = client.get("/knowledgebase/tool-inventory?q=read%20file")

    assert resp.status_code == 200
    items = resp.json()
    assert isinstance(items, list)
    assert any(item.get("id") == "file_operations.read" for item in items)
