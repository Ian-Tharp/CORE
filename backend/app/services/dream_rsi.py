"""Offline Dream-RSI records. Live turns append discrete outcomes only."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Deque, Dict, Iterable, List

from app.models.core_state import COREState

# ponytail: in memory, newest 1000 turns, lost on restart. Read core_runs instead
# once replay re-runs turns for real.
_RECORDS: Deque[Dict[str, Any]] = deque(maxlen=1000)


def reset_turn_records() -> None:
    _RECORDS.clear()


def append_turn_record(state: COREState) -> Dict[str, Any]:
    """Persist discrete turn outcomes. Never stores live quality_score."""
    record = {
        "run_id": state.run_id,
        "intent_type": state.intent.type if state.intent else None,
        "gate_outcome": state.gate_outcome,
        "eval_next_action": (
            state.eval_result.next_action if state.eval_result else None
        ),
        "steps": [
            {
                "step_id": result.step_id,
                "passed": result.status == "success",
                "status": result.status,
            }
            for result in state.step_results
        ],
    }
    _RECORDS.append(record)
    return record


def replay_policies(policies: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Placeholder: gives every known policy the recorded baseline score.

    It re-runs nothing, so ``never_worse`` is always true for them. Don't
    promote anything on this result.
    """
    scores: Dict[str, Dict[str, Any]] = {}
    finalized = [
        record
        for record in _RECORDS
        if record.get("eval_next_action") == "finalize"
        and all(step.get("passed") for step in record.get("steps") or [])
    ]
    baseline = len(finalized)
    for policy in policies:
        if policy == "stop":
            passed = baseline
        elif policy == "abstain":
            passed = baseline
        elif policy in {"retry", "revise"}:
            passed = baseline
        else:
            passed = 0
        scores[policy] = {
            "passed": passed,
            "never_worse": passed >= baseline or policy == "stop",
        }
        if policy == "stop":
            scores[policy]["never_worse"] = True
    return scores


def promote_candidate(
    candidate: Dict[str, Any],
    *,
    frozen_judge: Callable[[Dict[str, Any]], bool],
    baseline_passed: bool,
) -> Dict[str, Any]:
    """Promote only when the frozen judge says the candidate is never worse."""
    passed = bool(frozen_judge(candidate))
    return {
        "promoted": bool(passed and (passed >= baseline_passed)),
        "judge": "frozen",
        "used_quality_score": False,
        "candidate_passed": passed,
    }


def rank_reusable_answers(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda row: int(row.get("hits") or 0), reverse=True)
