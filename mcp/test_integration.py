"""
End-to-end check of mcp/: python test_integration.py

Starts the example MCP server and the registry on free localhost ports,
registers the one with the other, then lists and calls tools through the
registry's client manager. Exits with an error if any step fails.
"""

import asyncio
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from fastmcp import Client

import mcp_integration_routes  # noqa: F401  (only has to import)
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


async def check(weather: str, registry: str) -> None:
    for transport in (HERE / "servers" / "example_weather_server.py", weather):
        async with Client(transport) as client:  # stdio, then HTTP
            assert {tool.name for tool in await client.list_tools()} == TOOLS
            for resource in ("weather://current/all-cities", "weather://alerts/Tokyo"):
                assert await client.read_resource(resource)
            assert len(await client.list_prompts()) == 2

    async with httpx.AsyncClient(base_url=registry, timeout=30) as http:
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
