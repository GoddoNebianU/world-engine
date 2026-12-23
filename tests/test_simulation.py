"""模拟机构 LLM 输出 schema 的边界契约测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from world_engine.schemas import MoveSubject
from world_engine.simulation.models import (
    SceneDecision,
    SimulateOutput,
)


def test_simulate_output_accepts_short_prose_but_rejects_blank() -> None:
    assert SimulateOutput(narrative="门开了。").narrative == "门开了。"
    with pytest.raises(ValidationError):
        _ = SimulateOutput(narrative="  \n ")


def test_simulate_output_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        _ = SimulateOutput.model_validate_json('{"narrative": "门开了。", "summary": "多"}')


def test_decision_accepts_empty_and_parses_changes() -> None:
    empty = SceneDecision(lines=[], changes=[], time_passed_minutes=0)
    assert empty.changes == []
    raw = (
        '{"lines": [], "time_passed_minutes": 25, '
        '"changes": [{"kind": "move", "subject": "甲", '
        '"to_location": "hall"}]}'
    )
    out = SceneDecision.model_validate_json(raw)
    assert out.time_passed_minutes == 25
    assert isinstance(out.changes[0], MoveSubject)
    with pytest.raises(ValidationError):
        _ = SceneDecision(lines=[], changes=[], time_passed_minutes=-1)


def test_decision_rejects_goal_updates_channel() -> None:
    with pytest.raises(ValidationError):
        _ = SceneDecision.model_validate_json(
            '{"lines": [], "time_passed_minutes": 5, "goal_updates": []}'
        )


def test_decision_requires_explicit_lines() -> None:
    with pytest.raises(ValidationError):
        _ = SceneDecision.model_validate_json('{"time_passed_minutes": 1, "changes": []}')


@pytest.mark.parametrize(
    "kind",
    [
        "spawn_character",
        "spawn_location",
        "retire_character",
        "retire_location",
        "update_goal",
        "set_mainline",
        "add_subgoal",
        "return",
        "schedule",
    ],
)
def test_decision_rejects_nonphysical_change_types(kind: str) -> None:
    with pytest.raises(ValidationError, match="union_tag_invalid"):
        _ = SceneDecision.model_validate(
            {"lines": [], "changes": [{"kind": kind}], "time_passed_minutes": 1}
        )
