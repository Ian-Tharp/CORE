"""Choose loop, Catalyst, or Council after comprehension.

The default path stays one C-O-R-E turn. Underspecified option space may
enter Catalyst. Irreversible value tradeoffs may enter Council only when
the caller opted in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

from app.models.core_state import UserIntent

RunMode = Literal["loop", "catalyst", "council"]

_CATALYST_PATTERNS = (
    r"\bbrainstorm\b",
    r"\bdesign options\b",
    r"\bseveral options\b",
    r"\bhow might we\b",
    r"\bexplore ideas\b",
    r"\bideate\b",
    r"\balternatives\b",
    r"\bwhat are some ways\b",
)

_COUNCIL_PATTERNS = (
    r"\bshould we\b",
    r"\bis it ethical\b",
    r"\btrade-?offs?\b",
    r"\bwhether to\b",
    r"\bmoral\b",
    r"\bpermanently delete\b",
    r"\birreversible\b",
)


@dataclass(frozen=True)
class ModeDecision:
    suggested_mode: RunMode
    run_mode: RunMode
    reason: str


def _matches(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def decide_run_mode(
    user_input: str,
    intent: Optional[UserIntent],
    *,
    gate_outcome: Optional[str],
    config: Optional[Dict[str, Any]] = None,
) -> ModeDecision:
    """Return the suggested shape and the mode the graph should actually run."""
    config = config or {}
    if intent is None or gate_outcome in ("clarify", "refuse"):
        return ModeDecision("loop", "loop", "gate blocked or intent missing")
    if intent.type not in ("task", "question"):
        return ModeDecision("loop", "loop", "conversation stays on the loop")

    text = f"{user_input} {intent.description}".strip()
    if _matches(text, _COUNCIL_PATTERNS):
        opted_in = bool(config.get("council_opt_in"))
        return ModeDecision(
            "council",
            "council" if opted_in else "loop",
            "irreversible value tradeoff",
        )
    if _matches(text, _CATALYST_PATTERNS) or (
        intent.confidence < 0.75 and len(intent.ambiguities) >= 2
    ):
        if config.get("disable_catalyst"):
            return ModeDecision("catalyst", "loop", "catalyst disabled by config")
        return ModeDecision("catalyst", "catalyst", "underspecified option space")
    return ModeDecision("loop", "loop", "clear reversible work")
