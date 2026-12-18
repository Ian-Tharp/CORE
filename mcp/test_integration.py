"""
End-to-end check of mcp/: python test_integration.py

Starts the example MCP server and the registry on free localhost ports,
registers the one with the other, then lists and calls tools through the
registry's client manager. Also checks that nothing but the health check answers
without the service key. Exits with an error if any step fails.
"""

import asyncio
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from starlette.websockets import WebSocketDisconnect

os.environ["MCP_SECRET_KEY"] = secrets.token_hex(32)  # read on import

import auth
import mcp_integration_routes
from mcp_client_manager import MCPClientManager, MCPRequest

HERE = Path(__file__).parent
TOOLS = {"get_current_weather", "get_weather_forecast", "compare_weather"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        assert process.poll() is None, f"{process.args} exited"
        try:
            socket.create_connection(("127.0.0.1", port), 1).close()
            return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"nothing listens on port {port}")


def check_auth(http) -> None:
    """Every route in the API needs the key, and no key at all closes the service."""
    paths = http.get("/openapi.json").json()["paths"]
    routes = [(m, p) for p in paths for m in paths[p] if p != "/health"]
    assert len(routes) >= 6, routes
    for header in (None, "Bearer wrong", f"Basic {auth.settings.secret_key}"):
        for method, path in routes:
            headers = {"Authorization": header} if header else {}
            response = http.request(method, path, headers=headers)
            assert response.status_code == 401, (method, path, response.status_code)


def check_integration_routes() -> None:
    app = FastAPI()
    app.include_router(mcp_integration_routes.router)
    http = TestClient(app)
    check_auth(http)
    with http.websocket_connect("/mcp/stream", headers=auth.auth_headers()) as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
    try:
        with http.websocket_connect("/mcp/stream"):
            raise AssertionError("/mcp/stream accepted a client without the key")
    except WebSocketDisconnect as exc:
        assert exc.code == 1008

    key = auth.settings.secret_key
    for unset in ("", auth.PLACEHOLDER_KEY):
        auth.settings.secret_key = unset
        response = http.get("/mcp/discover?user_id=u", headers=auth.auth_headers())
        assert response.status_code == 503, response.status_code
    auth.settings.secret_key = key


async def check(weather: str, registry: str) -> None:
    for transport in (HERE / "servers" / "example_weather_server.py", weather):
        async with Client(transport) as client:  # stdio, then HTTP
            assert {tool.name for tool in await client.list_tools()} == TOOLS
            for resource in ("weather://current/all-cities", "weather://alerts/Tokyo"):
                assert await client.read_resource(resource)
            assert len(await client.list_prompts()) == 2

    async with httpx.AsyncClient(
        base_url=registry, timeout=30, headers=auth.auth_headers()
    ) as http:
        created = await http.post(
            "/servers", json={"name": "Weather", "url": weather, "server_type": "tools"}
        )
        assert created.status_code == 200, created.text
        server_id = created.json()["id"]
        renamed = await http.patch(f"/servers/{server_id}", json={"url": weather})
        assert renamed.json()["url"] == weather, renamed.text
        configured = await http.post(
            "/users/servers", params={"user_id": "u"}, json={"server_id": server_id}
        )
        assert configured.status_code == 200, configured.text

    manager = MCPClientManager(registry_url=registry)
    assert await manager.initialize_user_servers("u")
    found = (await manager.discover_tools("u"))["Weather"]
    assert {tool["name"] for tool in found} == TOOLS
    assert all(tool["parameters"]["properties"] for tool in found)
    for _ in range(2):  # the second call reuses the pooled connection
        response = await manager.call_tool(
            "u",
            server_id,
            MCPRequest(tool_name="get_current_weather", parameters={"city": "Tokyo"}),
        )
        assert response.success, response.error
        assert "Tokyo" in response.model_dump_json()
    denied = await manager.call_tool(
        "someone-else", server_id, MCPRequest(tool_name="get_current_weather")
    )
    assert not denied.success
    await manager.close()


def main() -> None:
    weather_port, registry_port = free_port(), free_port()
    serve = "import sys; from servers.example_weather_server import mcp; "
    serve += "mcp.run(transport='http', host='127.0.0.1', port=int(sys.argv[1]))"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = Path(tmp, "registry.db").as_posix()
        processes = [
            subprocess.Popen(
                [sys.executable, "-c", serve, str(weather_port)], cwd=HERE
            ),
            subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "mcp_registry_service:app"]
                + ["--host", "127.0.0.1", "--port", str(registry_port)],
                cwd=HERE,
                env={**os.environ, "MCP_DATABASE_URL": f"sqlite:///{db}"},
            ),
        ]
        try:
            wait_for(weather_port, processes[0])
            wait_for(registry_port, processes[1])
            with httpx.Client(base_url=f"http://127.0.0.1:{registry_port}") as http:
                assert http.get("/health").status_code == 200
                check_auth(http)
                origin = {"Origin": "https://example.com"}
                allowed = http.get("/health", headers=origin).headers
                assert "access-control-allow-origin" not in allowed
            check_integration_routes()
            asyncio.run(
                check(
                    f"http://127.0.0.1:{weather_port}/mcp",
                    f"http://127.0.0.1:{registry_port}",
                )
            )
        finally:
            for process in processes:
                process.terminate()
                process.wait()
    print("OK")


if __name__ == "__main__":
    main()
