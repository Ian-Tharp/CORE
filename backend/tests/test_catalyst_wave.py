"""Slice 3.2/3.5: capped Catalyst wave with champion, dissent, and narrative."""

from __future__ import annotations

from app.services.catalyst_wave import (
    MAX_WAVE_SIZE,
    run_catalyst_wave,
    select_framework_families,
)


def test_wave_caps_at_four_and_rotates_families():
    families = select_framework_families(count=8)
    assert len(families) == MAX_WAVE_SIZE
    assert len(set(families)) == MAX_WAVE_SIZE

    result = run_catalyst_wave("brainstorm landing page options")
    assert result["wave_size"] <= MAX_WAVE_SIZE
    assert len(result["candidates"]) <= MAX_WAVE_SIZE
    families_used = [item["family"] for item in result["candidates"]]
    assert families_used == families[: len(families_used)]


def test_plurality_window_keeps_every_candidate_until_cull():
    result = run_catalyst_wave("explore ideas for onboarding")
    window = result["plurality_window"]
    assert len(window) == len(result["candidates"])
    assert result["window_closed"] is True
    assert result["cull_frozen"] is True


def test_frozen_cull_cannot_revive_dropped_candidates():
    ideas = [
        {
            "title": "Keep A",
            "family": "Design Thinking",
            "score": 0.9,
            "emotional_anchor": "belonging",
        },
        {
            "title": "Keep B",
            "family": "SCAMPER",
            "score": 0.8,
            "emotional_anchor": "clarity",
        },
        {
            "title": "Drop C",
            "family": "TRIZ",
            "score": 0.2,
            "emotional_anchor": "relief",
        },
        {
            "title": "Drop D",
            "family": "Synectics",
            "score": 0.1,
            "emotional_anchor": "wonder",
        },
    ]
    result = run_catalyst_wave("options", candidates=ideas)
    culled = {item["title"] for item in result["culled"]}
    assert "Drop C" in culled and "Drop D" in culled
    revived = run_catalyst_wave(
        "options",
        candidates=[{**item, "score": 0.99} for item in ideas],
        frozen_culled=culled,
    )
    revived_titles = {item["title"] for item in revived["survivors"]}
    assert "Drop C" not in revived_titles
    assert "Drop D" not in revived_titles


def test_champion_and_one_dissent_are_returned():
    result = run_catalyst_wave("how might we improve the command deck")
    assert result["champion"]["title"]
    assert result["dissent"]["title"]
    assert result["champion"]["title"] != result["dissent"]["title"]


def test_synthesis_keeps_emotional_narrative_anchor():
    result = run_catalyst_wave("brainstorm a welcome ritual")
    synthesis = result["synthesis"]
    assert synthesis["emotional_anchor"]
    assert synthesis["emotional_anchor"] == result["champion"]["emotional_anchor"]
    assert "narrative" in synthesis
    assert synthesis["narrative"]
