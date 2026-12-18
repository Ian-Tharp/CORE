"""A fresh install is closed: it has its own key, and only known hosts reach it."""

import base64
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from dotenv import dotenv_values
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import auth

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
needs_repo = pytest.mark.skipif(
    not (REPO / "docker-compose.yml").exists(),
    reason="needs the whole repository, not only the backend image",
)


# --- The generated key ------------------------------------------------------


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    """An install with no key, whose .env file is in tmp_path."""
    path = tmp_path / ".env"
    monkeypatch.setattr(auth, "ENV_FILE", path)
    monkeypatch.setattr(auth, "VALID_API_KEYS", set())
    # setenv, not delenv: the original value then comes back after the test.
    monkeypatch.setenv("CORE_API_KEY", "")
    return path


def test_first_start_saves_a_key_without_logging_it(env_file, caplog):
    caplog.set_level("DEBUG")
    auth.ensure_api_key()
    key = dotenv_values(env_file)["CORE_API_KEY"]
    assert len(key) >= 32
    assert os.environ["CORE_API_KEY"] == key
    assert auth.VALID_API_KEYS == {key}
    assert str(env_file) in caplog.text
    assert key[:6] not in caplog.text


@pytest.mark.parametrize("ending", ["", "\n"])
def test_other_settings_stay_untouched(env_file, ending):
    before = "# mine\nCORE_API_KEY=\nOPENAI_API_KEY='a b'" + ending
    env_file.write_bytes(before.encode())
    auth.ensure_api_key()
    assert env_file.read_text().startswith(before)
    assert dotenv_values(env_file)["OPENAI_API_KEY"] == "a b"
    assert dotenv_values(env_file)["CORE_API_KEY"]


def test_existing_key_is_kept(env_file, monkeypatch):
    env_file.write_text("CORE_API_KEY=mine\n")
    auth.ensure_api_key()
    assert os.environ["CORE_API_KEY"] == "mine"
    monkeypatch.setenv("CORE_API_KEY", "from-the-environment")
    auth.ensure_api_key()
    assert os.environ["CORE_API_KEY"] == "from-the-environment"
    assert env_file.read_text() == "CORE_API_KEY=mine\n"


def test_workers_that_start_together_agree_on_one_key(env_file):
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(auth._read_or_create_key, [env_file] * 8))
    assert len({key for key, _ in results}) == 1
    assert [created for _, created in results].count(True) == 1
    assert env_file.read_text().count("CORE_API_KEY=") == 1


def test_unwritable_file_is_reported_and_nothing_is_open(env_file, caplog):
    env_file.mkdir()  # opening a folder fails on every system, also for root
    auth.ensure_api_key()
    assert auth.VALID_API_KEYS == set()
    assert "Set CORE_API_KEY in the environment" in caplog.text


def test_startup_log_never_shows_part_of_the_key(monkeypatch, caplog):
    from app.config.startup_validator import validate_startup_config

    caplog.set_level("DEBUG")
    monkeypatch.setenv("CORE_API_KEY", "zq7x-and-the-rest")
    validate_startup_config()
    assert "zq7x" not in caplog.text


def test_key_set_only_in_the_env_file_works_on_every_route(tmp_path):
    """app.auth reads its keys on import, so .env must be loaded before that."""
    (tmp_path / ".env").write_text("CORE_API_KEY=only-in-the-file\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CORE_API_KEY")}
    code = "from app.auth import VALID_API_KEYS; print(*VALID_API_KEYS)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**env, "PYTHONPATH": str(BACKEND)},
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "only-in-the-file", result.stderr


@needs_repo
def test_compose_files_have_auth_on_and_no_shared_key():
    import yaml

    files = {p.name: p.read_text("utf-8-sig") for p in REPO.glob("docker-compose*.yml")}
    assert len(files) >= 3
    for name, text in files.items():
        assert "core_dev_key" not in text, name
        yaml.safe_load(text)
    backend = yaml.safe_load(files["docker-compose.yml"])["services"]["core-backend"]
    assert "CORE_AUTH_DISABLED=${CORE_AUTH_DISABLED:-false}" in backend["environment"]


# --- Who may connect --------------------------------------------------------


@pytest.mark.parametrize(
    "host, status",
    [
        ("localhost:8001", 200),
        ("127.0.0.1:8001", 200),
        ("[::1]:8001", 200),
        ("core-backend:8001", 200),
        ("core:8001", 200),
        ("rebound.example:8001", 400),
        ("localhost.rebound.example", 400),
        ("core.rebound.example", 400),
    ],
)
def test_only_known_hosts_are_answered(host, status):
    from app.main import app

    response = TestClient(app).get("/health/live", headers={"host": host})
    assert response.status_code == status


def test_more_hosts_can_be_allowed(monkeypatch):
    from app.main import _allowed_hosts

    monkeypatch.setenv("CORE_ALLOWED_HOSTS", "Core.example:8001, *.lan")
    assert _allowed_hosts()[-2:] == ["core.example", "*.lan"]
    assert "localhost" in _allowed_hosts()


def _key_protocol(key: str) -> str:
    encoded = base64.urlsafe_b64encode(key.encode()).decode().rstrip("=")
    return f"core.key.{encoded}"


ORIGIN = {"origin": "http://localhost:4200"}


@pytest.fixture
def ws_client(monkeypatch):
    from app.main import app

    monkeypatch.setenv("CORE_AUTH_DISABLED", "false")
    monkeypatch.setenv("CORE_API_KEY", "a-valid~key?")
    return TestClient(app, headers={"host": "localhost"})


@pytest.mark.parametrize("path", ["/ws/audit", "/ws/agent/audit"])
@pytest.mark.parametrize(
    "headers, protocols",
    [
        ({}, None),
        (ORIGIN, None),
        (ORIGIN, ["core"]),
        ({"x-api-key": "wrong"}, None),
        (ORIGIN, ["core", _key_protocol("wrong")]),
        (ORIGIN, ["core", "core.key.%%%"]),
        (ORIGIN, ["core", "core.key.____"]),
        # A valid key doesn't make up for a foreign origin.
        ({"origin": "https://evil.test", "x-api-key": "a-valid~key?"}, None),
    ],
)
def test_websocket_refuses_clients_without_a_key(ws_client, path, headers, protocols):
    with pytest.raises(WebSocketDisconnect) as exc:
        with ws_client.websocket_connect(path, protocols, headers=dict(headers)):
            pass
    assert exc.value.code == 1008


@pytest.mark.parametrize("path", ["/ws/audit", "/ws/agent/audit"])
def test_websocket_refuses_a_key_in_the_url(ws_client, path):
    with pytest.raises(WebSocketDisconnect):
        with ws_client.websocket_connect(path + "?api_key=a-valid~key?"):
            pass


@pytest.mark.parametrize("path", ["/ws/audit", "/ws/agent/audit"])
@pytest.mark.parametrize("origin", ["http://localhost:4200", "app://core"])
def test_websocket_accepts_a_key(ws_client, path, origin):
    with ws_client.websocket_connect(path, headers={"x-api-key": "a-valid~key?"}) as ws:
        assert ws.accepted_subprotocol is None
    protocols = ["core", _key_protocol("a-valid~key?")]
    # The browser UI and the packaged desktop app.
    with ws_client.websocket_connect(path, protocols, headers={"origin": origin}) as ws:
        # Browsers drop the connection unless one of their protocols comes back.
        assert ws.accepted_subprotocol == "core"


def test_system_resources_need_a_key(monkeypatch):
    from app.controllers.system_monitor import router

    monkeypatch.setenv("CORE_AUTH_DISABLED", "false")
    app = FastAPI()
    app.include_router(router)
    assert TestClient(app).get("/system/resources").status_code == 401
