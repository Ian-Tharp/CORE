"""Slice 5.1: nested spawn requires a ticket and may only narrow the parent."""

from __future__ import annotations

import pytest

from app.services.nesting_ticket import NestingError, authorize_spawn


def test_spawn_requires_atlas_ticket():
    with pytest.raises(NestingError, match="ticket"):
        authorize_spawn(
            ticket=None,
            parent_tools=["file_operations", "git"],
            child_tools=["file_operations"],
            depth=1,
            remaining_budget=3,
        )


def test_child_tools_must_be_strict_subset():
    with pytest.raises(NestingError, match="subset"):
        authorize_spawn(
            ticket="atlas-ticket-1",
            parent_tools=["file_operations"],
            child_tools=["file_operations", "git"],
            depth=1,
            remaining_budget=3,
        )


def test_depth_and_budget_ceilings_hold():
    with pytest.raises(NestingError, match="depth"):
        authorize_spawn(
            ticket="atlas-ticket-1",
            parent_tools=["file_operations", "git"],
            child_tools=["file_operations"],
            depth=3,
            remaining_budget=3,
            max_depth=2,
        )
    with pytest.raises(NestingError, match="budget"):
        authorize_spawn(
            ticket="atlas-ticket-1",
            parent_tools=["file_operations"],
            child_tools=[],
            depth=1,
            remaining_budget=0,
        )


def test_valid_ticket_authorizes_narrowed_child():
    grant = authorize_spawn(
        ticket="atlas-ticket-1",
        parent_tools=["file_operations", "git"],
        child_tools=["file_operations"],
        depth=1,
        remaining_budget=2,
        max_depth=2,
    )
    assert grant["allowed"] is True
    assert grant["child_tools"] == ["file_operations"]
