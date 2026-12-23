"""Example-B: race a synthesized graph plan against a fixed baseline."""

from __future__ import annotations

from typing import Any, Dict

from app.services.graph_eval import judge_graph_trace


def race_example_b(
    *, synthesized: Dict[str, Any], baseline: Dict[str, Any]
) -> Dict[str, Any]:
    """Score both traces with CORE Evaluation and pick a winner."""
    synth = judge_graph_trace(synthesized)
    base = judge_graph_trace(baseline)
    if synth["passed"] and not base["passed"]:
        winner = "synthesized"
    elif base["passed"] and not synth["passed"]:
        winner = "baseline"
    elif synth["passed"] and base["passed"]:
        winner = "tie"
    else:
        winner = "neither"
    return {
        "judge": "core_evaluation",
        "synthesized": synth,
        "baseline": base,
        "winner": winner,
    }
