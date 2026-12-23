"""Runs stored before a dependency upgrade must still load unchanged.

``langchain_0.json`` is a ``core_runs.state`` value written by the engine graph
on LangChain 0.3 and LangGraph 1.0.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.controllers import engine
from app.repository import run_repository

FIXTURE = Path(__file__).parent / "fixtures" / "runs" / "langchain_0.json"


@pytest.mark.asyncio
@pytest.mark.parametrize("column_type", [str, dict])
async def test_run_stored_before_langchain_1_loads_unchanged(column_type):
    text = FIXTURE.read_text(encoding="utf-8")
    stored = json.loads(text)
    row = {"run_id": stored["run_id"], "state": text if column_type is str else stored}
    with patch.object(run_repository, "get_run", AsyncMock(return_value=row)):
        state = await engine._load_run(stored["run_id"])

    assert state.plan and state.step_results and state.eval_result
    assert state.is_complete()
    loaded = json.loads(run_repository._serialize(state.model_dump()))
    assert {key: loaded[key] for key in stored} == stored
    assert not any(loaded[key] for key in loaded.keys() - stored.keys())
