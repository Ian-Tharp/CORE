"""Capped Catalyst wave: ≤4 families, plurality window, frozen cull."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

MAX_WAVE_SIZE = 4
_CULL_THRESHOLD = 0.5
_ROTATION = 0

_FALLBACK_FAMILIES = (
    "Design Thinking",
    "SCAMPER",
    "Six Thinking Hats (Edward de Bono)",
    "Lateral Thinking (de Bono)",
    "Synectics",
    "TRIZ (Theory of Inventive Problem Solving)",
    "Mind Mapping",
)

_FAMILY_ANCHORS = {
    "Design Thinking": "the person who has to live with the result",
    "SCAMPER": "the relief of changing one stuck assumption",
    "Six Thinking Hats (Edward de Bono)": "the tension between caution and hope",
    "Lateral Thinking (de Bono)": "the surprise of seeing the problem sideways",
    "Synectics": "the wonder of making the familiar strange",
    "TRIZ (Theory of Inventive Problem Solving)": "the frustration of a real contradiction",
    "Mind Mapping": "the need to see the whole field at once",
}


def _csv_path() -> Optional[Path]:
    env = os.getenv("CATALYST_FRAMEWORKS_CSV")
    if env:
        path = Path(env)
        return path if path.is_file() else None
    sibling = (
        Path(__file__).resolve().parents[4]
        / "Catalyst Thinking"
        / "creative-frameworks.csv"
    )
    return sibling if sibling.is_file() else None


def load_framework_families() -> List[str]:
    path = _csv_path()
    if path is None:
        return list(_FALLBACK_FAMILIES)
    families: List[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            name = (row.get("Framework") or "").strip()
            if name and name not in families:
                families.append(name)
    return families or list(_FALLBACK_FAMILIES)


def select_framework_families(count: int = MAX_WAVE_SIZE) -> List[str]:
    """Return up to four rotating families without advancing the wave cursor."""
    families = load_framework_families()
    size = min(max(count, 1), MAX_WAVE_SIZE, len(families))
    start = _ROTATION % len(families)
    ordered = families[start:] + families[:start]
    return ordered[:size]


def _advance_rotation(step: int) -> None:
    global _ROTATION
    families = load_framework_families()
    if families:
        _ROTATION = (_ROTATION + step) % len(families)


def reset_framework_rotation() -> None:
    global _ROTATION
    _ROTATION = 0


def _seed_candidates(prompt: str, families: List[str]) -> List[Dict[str, Any]]:
    seeds: List[Dict[str, Any]] = []
    for index, family in enumerate(families):
        seeds.append(
            {
                "title": f"{family} take on {prompt[:48]}".strip(),
                "family": family,
                "description": f"Apply {family} to: {prompt}",
                "emotional_anchor": _FAMILY_ANCHORS.get(
                    family, "the human stake in getting this right"
                ),
                "score": round(0.92 - (index * 0.12), 2),
            }
        )
    return seeds


def _normalize_candidates(
    candidates: Iterable[Dict[str, Any]], families: List[str]
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for index, raw in enumerate(list(candidates)[:MAX_WAVE_SIZE]):
        family = str(raw.get("family") or families[index % len(families)])
        normalized.append(
            {
                "title": str(raw.get("title") or f"Candidate {index + 1}"),
                "family": family,
                "description": str(raw.get("description") or ""),
                "emotional_anchor": str(
                    raw.get("emotional_anchor")
                    or _FAMILY_ANCHORS.get(
                        family, "the human stake in getting this right"
                    )
                ),
                "score": float(raw.get("score") or 0.0),
            }
        )
    return normalized


def run_catalyst_wave(
    prompt: str,
    *,
    candidates: Optional[List[Dict[str, Any]]] = None,
    frozen_culled: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Run one bounded diverge/cull/synthesize wave."""
    families = select_framework_families(MAX_WAVE_SIZE)
    _advance_rotation(len(families))
    wave = (
        _normalize_candidates(candidates, families)
        if candidates
        else _seed_candidates(prompt, families)
    )
    plurality_window = [dict(item) for item in wave]
    frozen = set(frozen_culled or [])
    survivors: List[Dict[str, Any]] = []
    culled: List[Dict[str, Any]] = []
    for item in wave:
        if item["title"] in frozen or item["score"] < _CULL_THRESHOLD:
            culled.append(item)
        else:
            survivors.append(item)
    survivors.sort(key=lambda item: item["score"], reverse=True)
    if len(survivors) < 2:
        remaining = [item for item in wave if item not in survivors]
        remaining.sort(key=lambda item: item["score"], reverse=True)
        for item in remaining:
            if item["title"] in frozen:
                continue
            survivors.append(item)
            if item in culled:
                culled.remove(item)
            if len(survivors) >= 2:
                break
    champion = survivors[0] if survivors else wave[0]
    dissent = next(
        (item for item in survivors[1:] if item["title"] != champion["title"]),
        survivors[1] if len(survivors) > 1 else champion,
    )
    synthesis = {
        "champion": champion["title"],
        "dissent": dissent["title"],
        "emotional_anchor": champion["emotional_anchor"],
        "narrative": (
            f"{champion['title']} holds because it stays with "
            f"{champion['emotional_anchor']}. "
            f"{dissent['title']} remains as the dissenting alternative."
        ),
        "ranking_only": False,
    }
    return {
        "prompt": prompt,
        "wave_size": len(wave),
        "families": families,
        "candidates": wave,
        "plurality_window": plurality_window,
        "window_closed": True,
        "cull_frozen": True,
        "survivors": survivors,
        "culled": culled,
        "champion": champion,
        "dissent": dissent,
        "synthesis": synthesis,
    }
