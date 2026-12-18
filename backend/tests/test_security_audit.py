"""Regression tests for the December 2026 security audit."""

import subprocess
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.core.tools.dispatcher import (
    DatabaseTool,
    FileOperationsTool,
    GitTool,
    WebResearchTool,
)

# --- tool dispatcher: parameters come from a model ---------------------------


@pytest.fixture
def repo(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (tmp_path / "outside.txt").write_text("OUTSIDE\n")
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    (ws / "a.txt").write_text("one\n")
    subprocess.run(["git", "add", "a.txt"], cwd=ws, check=True)
    (ws / "a.txt").write_text("two\n")
    return ws


@pytest.mark.parametrize(
    "action,args",
    [
        ("diff", ["--output=../written.txt"]),
        ("diff", ["--output", "written.txt"]),
        ("diff", ["--no-index", "a.txt", "b.txt"]),
        ("diff", ["a.txt", "../outside.txt"]),
        ("diff", ["a.txt", "..\\outside.txt"]),
        ("diff", ["a.txt", "/etc/hostname"]),
        ("diff", ["a.txt", "C:/outside.txt"]),
        ("branch", ["new-branch"]),
        ("branch", ["-D", "main"]),
    ],
)
def test_git_args_cannot_write_or_leave_workspace(repo, action, args):
    with patch("app.core.tools.dispatcher.subprocess.run") as run:
        out = GitTool(str(repo)).execute({"action": action, "args": args})
    assert out["status"] == "error"
    run.assert_not_called()


def test_git_read_args_still_work(repo):
    tool = GitTool(str(repo))
    for action, args in [
        ("diff", ["--stat"]),
        ("diff", ["--", "a.txt"]),
        ("ls-files", ["-o"]),
        ("branch", ["-a"]),
    ]:
        assert tool.execute({"action": action, "args": args})["status"] == "success"
    with patch("app.core.tools.dispatcher.subprocess.run") as run:
        tool.execute({"action": "log", "args": ["main..feature/x", "HEAD~2.."]})
    run.assert_called_once()


@pytest.mark.parametrize("path", [".git/config", "sub/.GIT/config", ".git./config"])
def test_file_tool_cannot_write_git_metadata(tmp_path, path):
    out = FileOperationsTool(str(tmp_path)).execute(
        {"action": "write", "path": path, "content": "x"}
    )
    assert out["status"] == "error"
    assert list(tmp_path.iterdir()) == []


def test_git_ignores_bare_repository_layout_in_workspace(tmp_path):
    files = FileOperationsTool(str(tmp_path))
    for path, content in {
        "HEAD": "ref: refs/heads/main\n",
        "objects/x": "",
        "refs/x": "",
        "config": "[core]\n\trepositoryformatversion = 0\n\tbare = true\n",
    }.items():
        assert files.execute({"action": "write", "path": path, "content": content})
    out = GitTool(str(tmp_path)).execute({"action": "branch"})
    assert out["status"] == "error"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:1/",
        "http://[::1]:1/",
        "http://[::ffff:127.0.0.1]:1/",
        "http://169.254.169.254/",
        "http://192.168.0.1/",
    ],
)
def test_web_research_refuses_internal_addresses(url):
    with patch("httpx.HTTPTransport.handle_request") as send:
        out = WebResearchTool().execute({"url": url})
    assert "not a public address" in out["result"]
    send.assert_not_called()


def test_web_research_refuses_redirect_to_internal_address():
    redirect = httpx.Response(302, headers={"location": "http://127.0.0.1:1/"})
    with patch("httpx.HTTPTransport.handle_request", return_value=redirect) as send:
        out = WebResearchTool().execute({"url": "http://8.8.8.8/"})
    assert "not a public address" in out["result"]
    send.assert_called_once()


@pytest.mark.parametrize(
    "method,endpoint",
    [
        ("GET", "admin/keys"),
        ("POST", "admin/keys"),
        ("POST", "agents"),
        ("POST", "knowledgebase/batch-upload"),
        ("GET", "knowledgebase/../admin/keys"),
        ("GET", "knowledgebase/%2e%2e/admin/keys"),
        ("POST", "conversations/../admin/keys"),
    ],
)
def test_database_tool_is_limited_to_documented_endpoints(method, endpoint):
    with patch("app.core.tools.dispatcher.httpx.Client") as client:
        out = DatabaseTool(api_key="k").execute(
            {"method": method, "endpoint": endpoint}
        )
    assert out["status"] == "error"
    client.assert_not_called()


# --- HTTP and WebSocket surface ----------------------------------------------


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/conversations/"),
        ("GET", "/conversations/some-id"),
        ("POST", "/conversations/"),
        ("PATCH", "/conversations/some-id"),
        ("DELETE", "/health/history/prune"),
        ("POST", "/local-llm/pull"),
    ],
)
def test_endpoint_requires_api_key(monkeypatch, method, path):
    from app.controllers import conversations, health, local_llm

    monkeypatch.delenv("CORE_AUTH_DISABLED", raising=False)
    app = FastAPI()
    for module in (conversations, health, local_llm):
        app.include_router(module.router)
    client = TestClient(app, raise_server_exceptions=False)
    assert client.request(method, path, json={}).status_code == 401


@pytest.mark.parametrize("path", ["/ws/audit", "/ws/agent/audit"])
def test_websocket_checks_browser_origin(path, monkeypatch):
    """Also with auth off, when it is the only check."""
    from app.main import app

    monkeypatch.setenv("CORE_AUTH_DISABLED", "true")
    client = TestClient(app, headers={"host": "localhost"})
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(path, headers={"origin": "https://evil.test"}):
            pass
    assert exc.value.code == 1008

    for headers in ({}, {"origin": "http://localhost:4200"}):
        with client.websocket_connect(path, headers=headers) as ws:
            assert ws.receive_json()["type"] in ("connection", "connected")


def test_json_body_requires_json_content_type(monkeypatch):
    """Without this a web page can send JSON cross-origin with no CORS preflight."""
    from app.controllers.admin import router

    monkeypatch.setenv("CORE_AUTH_DISABLED", "true")
    app = FastAPI()
    app.include_router(router)
    resp = TestClient(app).post("/admin/keys", content=b'{"name": "x"}')
    assert resp.status_code == 422


def test_admin_webhook_routes_await_the_service(monkeypatch):
    """These routes called async service methods without awaiting them."""
    from app.controllers import admin
    from app.services import webhook_service

    async def _none(*args, **kwargs):
        return None

    async def _deliveries(webhook_id=None, limit=50):
        return [{"webhook_id": webhook_id, "limit": limit}]

    repo = webhook_service.webhook_repository
    monkeypatch.setattr(repo, "create_registration", _none)
    monkeypatch.setattr(repo, "delete_registration", _none)
    monkeypatch.setattr(repo, "get_deliveries", _deliveries)
    monkeypatch.setattr(admin.audit, "log", _none)
    service = webhook_service.WebhookService()
    monkeypatch.setattr(admin, "get_webhook_service", lambda: service)

    app = FastAPI()
    app.include_router(admin.router)
    app.dependency_overrides[admin.get_api_key] = lambda: {
        "name": "test",
        "permissions": ["*"],
    }
    app.dependency_overrides[admin.require_api_key] = lambda: "test"
    client = TestClient(app)
    body = {"url": "https://example.com/h", "events": ["run.completed"], "name": "n"}
    created = client.post("/admin/webhooks", json=body)
    assert created.status_code == 200, created.text
    path = f"/admin/webhooks/{created.json()['id']}"
    recent = client.get("/admin/webhooks/deliveries", params={"limit": 5})
    assert recent.status_code == 200, recent.text
    assert recent.json()["deliveries"] == [{"webhook_id": None, "limit": 5}]
    assert client.delete(path).status_code == 200
    assert client.delete(path).status_code == 404
