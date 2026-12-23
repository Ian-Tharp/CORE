"""Slice 4.1: branch residues join through a frozen schema, not an LLM vote."""

from __future__ import annotations

import pytest

from app.services.join_node import JoinError, join_residues


def test_join_accepts_schema_valid_residues():
    joined = join_residues(
        [
            {
                "branch_id": "a",
                "status": "success",
                "residue": {"claim": "plan is ready"},
            },
            {
                "branch_id": "b",
                "status": "partial",
                "residue": {"claim": "one gap remains"},
            },
        ]
    )
    assert joined["passed"] is True
    assert joined["method"] == "frozen_schema"
    assert [item["branch_id"] for item in joined["residues"]] == ["a", "b"]
    assert joined["failed_branches"] == []


def test_join_fails_closed_on_schema_violation():
    with pytest.raises(JoinError, match="schema"):
        join_residues(
            [
                {"branch_id": "a", "status": "success", "residue": {"claim": "ok"}},
                {"branch_id": "b", "vote": "looks fine"},
            ]
        )


def test_join_records_failed_branches_without_llm_override():
    joined = join_residues(
        [
            {
                "branch_id": "a",
                "status": "success",
                "residue": {"claim": "ok"},
            },
            {
                "branch_id": "b",
                "status": "failure",
                "residue": {"claim": "tool crashed"},
            },
        ]
    )
    assert joined["passed"] is False
    assert joined["failed_branches"] == ["b"]
    assert joined["method"] == "frozen_schema"
