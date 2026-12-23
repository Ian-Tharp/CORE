"""Agent factory lifecycle emits command-deck agent_activity frames."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from test_agent_factory_service import _make_factory, _make_instance


@pytest.mark.asyncio
async def test_cache_miss_emits_agent_ready():
    factory = _make_factory()
    created = _make_instance("agent-x")
    publisher = AsyncMock()

    with (
        patch.object(
            factory, "_create_agent_instance", new=AsyncMock(return_value=created)
        ),
        patch(
            "app.services.agent_factory_service.event_publisher",
            publisher,
            create=True,
        ),
    ):
        result = await factory.get_agent("agent-x")

    assert result is created
    publisher.agent_started.assert_awaited_once()
    kwargs = publisher.agent_started.await_args.kwargs
    assert kwargs["agent_id"] == "agent-x"
    assert kwargs["action"] == "ready"


@pytest.mark.asyncio
async def test_cache_hit_does_not_reemit():
    factory = _make_factory()
    existing = _make_instance("agent-1")
    factory._instance_cache["agent-1"] = existing
    publisher = AsyncMock()

    with patch(
        "app.services.agent_factory_service.event_publisher", publisher, create=True
    ):
        result = await factory.get_agent("agent-1")

    assert result is existing
    publisher.agent_started.assert_not_called()


@pytest.mark.asyncio
async def test_clear_cache_emits_agent_stopped():
    factory = _make_factory()
    factory._instance_cache["agent-1"] = _make_instance("agent-1")
    publisher = AsyncMock()

    with patch(
        "app.services.agent_factory_service.event_publisher", publisher, create=True
    ):
        factory.clear_cache("agent-1")
        await factory.flush_lifecycle_events()

    publisher.agent_complete.assert_awaited()
    kwargs = publisher.agent_complete.await_args.kwargs
    assert kwargs["agent_id"] == "agent-1"
    assert kwargs["action"] == "stopped"
