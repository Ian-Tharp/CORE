"""Slice 5.2: parent/child lineage, cluster phase, and residue contraction."""

from __future__ import annotations

from app.models.core_state import COREState
from app.services.mmcnc_lineage import contract_residue, record_lineage
from app.services.pass_packet import spawn_child_state


def test_lineage_records_parent_child_and_cluster_phase():
    parent = COREState(user_input="parent work")
    child = spawn_child_state(parent, user_input="child work")
    lineage = record_lineage(parent, child, cluster_phase="diverge")
    assert lineage["parent_run_id"] == parent.run_id
    assert lineage["child_run_id"] == child.run_id
    assert lineage["cluster_phase"] == "diverge"
    assert lineage["scale"] == "microcosm"


def test_residue_contraction_keeps_champion_and_one_dissent():
    contracted = contract_residue(
        champion={"title": "Keep this"},
        dissent={"title": "Hold this objection"},
        extras=[{"title": "drop me"}, {"title": "also drop"}],
    )
    assert contracted["champion"]["title"] == "Keep this"
    assert contracted["dissent"]["title"] == "Hold this objection"
    assert "extras" not in contracted
