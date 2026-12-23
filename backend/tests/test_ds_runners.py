"""Slice 4.3: CORE runners for DS node kinds, without mutating the DS registry."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.models.core_state import COREState
from app.services.ds_runners import CORE_KIND_RUNNERS, HONEST_LLM_FALLBACK, run_kind
from app.services.pass_packet import refresh_pass_packet


def _llm_reply(text: str) -> MagicMock:
    client = MagicMock()
    message = MagicMock()
    message.content = text
    choice = MagicMock()
    choice.message = message
    client.chat.completions.create.return_value = MagicMock(choices=[choice])
    return client


def test_runner_map_covers_required_kinds_only_as_core_adapters():
    assert set(CORE_KIND_RUNNERS) >= {
        "llm_call",
        "tool_call",
        "spawn_subagent",
        "wait_for_event",
    }


def test_tool_call_uses_dispatcher():
    dispatcher = MagicMock()
    dispatcher.dispatch.return_value = {"status": "success", "result": "ok"}
    result = run_kind(
        "tool_call",
        {"tool_name": "file_operations", "args": {"action": "read", "path": "a.py"}},
        dispatcher=dispatcher,
    )
    assert result["status"] == "success"
    dispatcher.dispatch.assert_called_once()


def test_tool_call_allowlist_blocks_unlisted_tool():
    dispatcher = MagicMock()
    parent = COREState(user_input="commit")
    parent.config["atlas_tools_available"] = ["file_ops"]
    result = run_kind(
        "tool_call",
        {"tool_name": "git", "args": {"action": "status"}},
        dispatcher=dispatcher,
        parent_state=parent,
    )
    assert result["status"] == "error"
    assert "allowlist" in str(result["result"])
    dispatcher.dispatch.assert_not_called()


def test_tool_call_file_ops_alias_is_allowed():
    dispatcher = MagicMock()
    dispatcher.dispatch.return_value = {"status": "success", "result": "ok"}
    parent = COREState(user_input="read")
    parent.config["atlas_tools_available"] = ["file_ops"]
    result = run_kind(
        "tool_call",
        {"tool_name": "file_operations", "args": {"action": "read", "path": "a.py"}},
        dispatcher=dispatcher,
        parent_state=parent,
    )
    assert result["status"] == "success"
    dispatcher.dispatch.assert_called_once_with(
        "file_operations", {"action": "read", "path": "a.py"}
    )


def test_tool_call_dry_runs_when_tools_disabled():
    dispatcher = MagicMock()
    parent = COREState(user_input="read")
    parent.config["enable_tools"] = False
    result = run_kind(
        "tool_call",
        {"tool_name": "file_operations", "args": {"action": "read", "path": "a.py"}},
        dispatcher=dispatcher,
        parent_state=parent,
    )
    assert result["status"] == "success"
    assert "Simulated execution" in str(result["result"])
    dispatcher.dispatch.assert_not_called()


def test_llm_call_returns_model_output_not_the_instruction():
    with patch(
        "app.dependencies.get_openai_client_sync",
        return_value=_llm_reply("Moved the archive after review."),
    ):
        result = run_kind("llm_call", {"instruction": "SENTINEL_INSTRUCTION"})
    assert result["status"] == "success"
    assert result["result"] == "Moved the archive after review."
    assert result["result"] != "SENTINEL_INSTRUCTION"


def test_llm_call_falls_back_without_echoing():
    with patch(
        "app.dependencies.get_openai_client_sync",
        side_effect=RuntimeError("no provider"),
    ):
        result = run_kind("llm_call", {"instruction": "SENTINEL_INSTRUCTION"})
    assert result["status"] == "error"
    assert result["result"] == HONEST_LLM_FALLBACK
    assert "SENTINEL_INSTRUCTION" not in str(result)


def test_wait_for_event_holds_for_hitl():
    result = run_kind("wait_for_event", {"event_type": "hitl_grant"})
    assert result["status"] == "waiting"
    assert result["event_type"] == "hitl_grant"


def test_spawn_subagent_inherits_pass_packet_paths_only():
    parent = COREState(user_input="parent")
    parent.config["atlas_selected_sources"] = [
        {"path": "Plan.md", "content": "secret body"}
    ]
    parent.config["atlas_tools_available"] = ["file_operations", "git"]
    parent.config["atlas_ticket"] = "atlas-ticket-1"
    parent.config["remaining_budget"] = 2
    refresh_pass_packet(parent)
    result = run_kind(
        "spawn_subagent",
        {
            "agent_name": "child",
            "task": "continue",
            "child_tools": ["file_operations"],
        },
        parent_state=parent,
    )
    assert result["status"] == "success"
    child = result["child"]
    assert child["parent_run_id"] == parent.run_id
    assert child["selected_paths"] == ["Plan.md"]
    assert "secret body" not in str(child)


def test_spawn_subagent_dry_runs_when_tools_disabled():
    parent = COREState(user_input="parent")
    parent.config["enable_tools"] = False
    parent.config["atlas_tools_available"] = ["file_operations"]
    parent.config["atlas_ticket"] = "atlas-ticket-1"
    parent.config["remaining_budget"] = 2
    result = run_kind(
        "spawn_subagent",
        {
            "agent_name": "child",
            "task": "continue",
            "child_tools": ["file_operations"],
        },
        parent_state=parent,
        enable_tools=False,
    )
    assert result["status"] == "success"
    assert result["result"] == "Simulated spawn_subagent"
    assert "child" not in result
