"""Values agent_repository hands to the database driver.

asyncpg takes JSONB parameters as JSON text and rejects lists and dicts. There
is no database here: the connection is fake and the test looks at its arguments.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.agent_models import AgentConfig, AgentUpdateRequest
from app.repository import agent_repository

FIELDS = {
    "personality_traits": {"curiosity": 0.5},
    "capabilities": [{"name": "c", "description": "d"}],
    "interests": ["one", "two"],
    "mcp_servers": [{"server_id": "memory", "tools": ["read_graph"], "config": {}}],
    "custom_tools": [{"name": "t"}],
}


@pytest.fixture
def connection():
    conn = MagicMock(execute=AsyncMock(return_value="UPDATE 1"), fetchval=AsyncMock())
    pool = MagicMock()
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
    with patch.object(agent_repository, "get_db_pool", AsyncMock(return_value=pool)):
        yield conn


def _written(query, *params):
    """{column: parameter} of an UPDATE."""
    columns = [part.split(" = ")[0].split()[-1] for part in query.split(",")[:-1]]
    return dict(zip(columns, params))


@pytest.mark.asyncio
async def test_update_and_create_hand_over_the_same_values(connection):
    updates = AgentUpdateRequest(**FIELDS).model_dump(exclude_none=True)
    await agent_repository.update_agent("a", updates)
    updated = _written(*connection.execute.await_args.args)

    agent = AgentConfig(
        agent_id="a",
        agent_name="A",
        agent_type="task_agent",
        display_name="A",
        system_prompt="You are a helpful test agent.",
        **FIELDS,
    )
    await agent_repository.create_agent(agent)
    created = connection.fetchval.await_args.args

    assert updated.keys() == FIELDS.keys()
    assert updated["interests"] == ["one", "two"]  # TEXT[], not JSONB
    for column in FIELDS:
        assert updated[column] in created
        if column != "interests":
            assert isinstance(updated[column], str)
    assert json.loads(updated["mcp_servers"]) == FIELDS["mcp_servers"]


@pytest.mark.asyncio
async def test_update_leaves_other_values_alone(connection):
    await agent_repository.update_agent(
        "a", {"is_active": False, "display_name": "B", "custom_tools": []}
    )
    written = _written(*connection.execute.await_args.args)
    assert written == {"is_active": False, "display_name": "B", "custom_tools": "[]"}
