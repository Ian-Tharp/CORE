"""Slice 4.6: synthesized graph plan races a fixed baseline under CORE Evaluation."""

from __future__ import annotations

from app.services.ab_benchmark import race_example_b


def test_example_b_scores_both_plans_with_evaluation():
    result = race_example_b(
        synthesized={
            "status": "completed",
            "nodes": [{"id": "s1", "kind": "llm_call", "status": "success"}],
        },
        baseline={
            "status": "failed",
            "nodes": [{"id": "b1", "kind": "tool_call", "status": "failure"}],
        },
    )
    assert result["synthesized"]["passed"] is True
    assert result["baseline"]["passed"] is False
    assert result["winner"] == "synthesized"
    assert result["judge"] == "core_evaluation"
