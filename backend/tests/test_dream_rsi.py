"""Slice 6: post-turn records, offline replay, frozen verifier, ranking."""

from __future__ import annotations

from app.models.core_state import COREState, EvaluationResult, StepResult, UserIntent
from app.services.dream_rsi import (
    append_turn_record,
    promote_candidate,
    rank_reusable_answers,
    replay_policies,
    reset_turn_records,
)


def setup_function() -> None:
    reset_turn_records()


def _finished_state() -> COREState:
    state = COREState(user_input="read main.py")
    state.intent = UserIntent(type="task", description="read", confidence=0.9)
    state.gate_outcome = "proceed"
    state.eval_result = EvaluationResult(
        overall_status="success",
        confidence=0.8,
        meets_requirements=True,
        quality_score=0.99,
        next_action="finalize",
    )
    state.step_results = [
        StepResult(
            step_id="s1",
            status="success",
            outputs={"result": "file body"},
            logs=["read main.py"],
        )
    ]
    return state


def test_post_turn_append_records_discrete_outcomes():
    record = append_turn_record(_finished_state())
    assert record["gate_outcome"] == "proceed"
    assert record["eval_next_action"] == "finalize"
    assert record["steps"][0]["passed"] is True
    assert "quality_score" not in record


def test_offline_replay_scores_discrete_policies():
    append_turn_record(_finished_state())
    scores = replay_policies(["retry", "revise", "abstain", "stop"])
    assert set(scores) == {"retry", "revise", "abstain", "stop"}
    assert scores["stop"]["never_worse"] is True


def test_promotion_uses_frozen_verifier_not_quality_score():
    candidate = {"name": "rewrite-judge", "quality_score": 1.0, "passed": False}
    decision = promote_candidate(
        candidate,
        frozen_judge=lambda item: bool(item.get("passed")),
        baseline_passed=True,
    )
    assert decision["promoted"] is False
    assert decision["judge"] == "frozen"
    assert decision["used_quality_score"] is False


def test_ranking_does_not_need_live_turn_fields():
    ranked = rank_reusable_answers(
        [
            {"answer": "alpha", "hits": 1},
            {"answer": "beta", "hits": 4},
        ]
    )
    assert ranked[0]["answer"] == "beta"
