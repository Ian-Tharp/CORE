"""Slice 2.5: identical recent tool/route calls reuse a cached result."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.core.agents.comprehension_agent import ComprehensionAgent
from app.core.tools.dispatcher import ToolDispatcher
from app.services.recent_query_cache import RecentQueryCache, reset_recent_query_cache


def setup_function() -> None:
    reset_recent_query_cache()


def test_cache_returns_stored_route_result():
    cache = RecentQueryCache(max_entries=4, ttl_seconds=60)
    cache.put(
        "kb.semantic-search", {"query": "core loop", "limit": 5}, "cached-context"
    )

    assert (
        cache.get("kb.semantic-search", {"query": "core loop", "limit": 5})
        == "cached-context"
    )
    assert cache.get("kb.semantic-search", {"query": "other", "limit": 5}) is None


def test_comprehension_kb_search_replays_without_second_http_call():
    agent = ComprehensionAgent.__new__(ComprehensionAgent)
    agent.model = "gpt-4o"
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = [
        {
            "title": "Loop notes",
            "similarity": 0.91,
            "description": "C-O-R-E",
        }
    ]
    client = MagicMock()
    client.post.return_value = response
    client.__enter__.return_value = client
    client.__exit__.return_value = False

    with patch.dict("os.environ", {"CORE_API_KEY": "test-key"}):
        with patch(
            "app.core.agents.comprehension_agent.httpx.Client", return_value=client
        ):
            first = agent.check_knowledge_base("core loop")
            second = agent.check_knowledge_base("core loop")

    assert first is not None and "Loop notes" in first
    assert second == first
    assert client.post.call_count == 1


def test_dispatcher_replays_identical_read_call():
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    handler = MagicMock()
    handler.execute.return_value = {"status": "success", "result": "ok"}
    dispatcher._handlers = {"database": handler}

    first = dispatcher.dispatch("database", {"action": "query", "sql": "select 1"})
    second = dispatcher.dispatch("database", {"action": "query", "sql": "select 1"})

    assert first == second == {"status": "success", "result": "ok"}
    assert handler.execute.call_count == 1


def test_dispatcher_does_not_replay_mutating_file_write():
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    handler = MagicMock()
    handler.execute.side_effect = [
        {"status": "success", "result": "wrote-1"},
        {"status": "success", "result": "wrote-2"},
    ]
    dispatcher._handlers = {"file_operations": handler}

    first = dispatcher.dispatch(
        "file_operations", {"action": "write", "path": "a.txt", "content": "x"}
    )
    second = dispatcher.dispatch(
        "file_operations", {"action": "write", "path": "a.txt", "content": "x"}
    )

    assert first["result"] == "wrote-1"
    assert second["result"] == "wrote-2"
    assert handler.execute.call_count == 2


def test_replay_stays_in_its_workspace_and_ends_with_a_write(tmp_path):
    def read(root):
        return ToolDispatcher(workspace_dir=str(root)).dispatch(
            "file_operations", {"action": "read", "path": "a.txt"}
        )["result"]

    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.txt").write_text(name)

    assert read(tmp_path / "one") == "one"
    assert read(tmp_path / "two") == "two"
    ToolDispatcher(workspace_dir=str(tmp_path / "one")).dispatch(
        "file_operations", {"action": "write", "path": "a.txt", "content": "new"}
    )
    assert read(tmp_path / "one") == "new"
