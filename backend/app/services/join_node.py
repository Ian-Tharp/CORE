"""Frozen-schema join for branch residues. No LLM vote."""

from __future__ import annotations

from typing import Any, Dict, List

import jsonschema

RESIDUE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["branch_id", "status", "residue"],
    "additionalProperties": False,
    "properties": {
        "branch_id": {"type": "string", "minLength": 1},
        "status": {"enum": ["success", "failure", "partial"]},
        "residue": {"type": "object"},
    },
}


class JoinError(ValueError):
    """Raised when a residue cannot join because the frozen schema failed."""


def join_residues(residues: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate every residue against the frozen schema and join them."""
    if not isinstance(residues, list) or not residues:
        raise JoinError("schema: residues must be a non-empty list")
    checked: List[Dict[str, Any]] = []
    for item in residues:
        try:
            jsonschema.validate(item, RESIDUE_SCHEMA)
        except jsonschema.ValidationError as exc:
            raise JoinError(f"schema: {exc.message}") from exc
        checked.append(item)
    failed = [item["branch_id"] for item in checked if item["status"] == "failure"]
    return {
        "passed": not failed,
        "method": "frozen_schema",
        "residues": checked,
        "failed_branches": failed,
    }
