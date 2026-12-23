"""Slice 3.1: optional Catalyst / Council modes after comprehension."""

from __future__ import annotations

from app.models.core_state import UserIntent
from app.services.mode_router import decide_run_mode


def _intent(
    intent_type: str = "task",
    description: str = "do the work",
    confidence: float = 0.9,
    ambiguities: list[str] | None = None,
) -> UserIntent:
    return UserIntent(
        type=intent_type,  # type: ignore[arg-type]
        description=description,
        confidence=confidence,
        ambiguities=ambiguities or [],
    )


def test_clear_reversible_work_stays_on_the_loop():
    decision = decide_run_mode(
        "read main.py and summarize it",
        _intent(description="summarize main.py"),
        gate_outcome="proceed",
        config={},
    )
    assert decision.suggested_mode == "loop"
    assert decision.run_mode == "loop"


def test_underspecified_option_space_may_enter_catalyst():
    decision = decide_run_mode(
        "brainstorm several design options for the landing page",
        _intent(description="explore landing page options", confidence=0.7),
        gate_outcome="proceed",
        config={},
    )
    assert decision.suggested_mode == "catalyst"
    assert decision.run_mode == "catalyst"


def test_irreversible_value_tradeoff_suggests_council_but_stays_opt_in():
    decision = decide_run_mode(
        "should we permanently delete the production user archive?",
        _intent(description="decide whether to delete the archive"),
        gate_outcome="proceed",
        config={},
    )
    assert decision.suggested_mode == "council"
    assert decision.run_mode == "loop"


def test_council_opt_in_allows_council_mode():
    decision = decide_run_mode(
        "should we permanently delete the production user archive?",
        _intent(description="decide whether to delete the archive"),
        gate_outcome="proceed",
        config={"council_opt_in": True},
    )
    assert decision.suggested_mode == "council"
    assert decision.run_mode == "council"


def test_blocked_gate_never_enters_optional_modes():
    decision = decide_run_mode(
        "brainstorm several design options",
        _intent(),
        gate_outcome="clarify",
        config={"council_opt_in": True},
    )
    assert decision.run_mode == "loop"
    assert decision.suggested_mode == "loop"


def test_conversation_intent_stays_on_the_loop():
    decision = decide_run_mode(
        "how are you?",
        _intent("conversation", "greeting"),
        gate_outcome="proceed",
        config={},
    )
    assert decision.run_mode == "loop"
