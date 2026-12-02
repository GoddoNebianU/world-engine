"""模拟机构 LLM 输出 schema 的边界契约测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from world_engine.schemas import MoveSubject
from world_engine.simulation.models import (
    ExtractOutput,
    ReviewVerdict,
    SimulateOutput,
)


def test_simulate_output_rejects_narrative_under_500_chars() -> None:
    with pytest.raises(ValidationError):
        _ = SimulateOutput(narrative="短" * 499)
    out = SimulateOutput(narrative="长" * 500)
    assert len(out.narrative) == 500


def test_simulate_output_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        _ = SimulateOutput.model_validate_json(f'{{"narrative": "{"长" * 500}", "summary": "多"}}')


def test_extract_output_defaults_empty_and_parses_changes() -> None:
    empty = ExtractOutput(time_passed_minutes=0)
    assert empty.changes == []
    raw = (
        '{"time_passed_minutes": 25, "changes": [{"kind": "move", "subject": "甲", '
        '"to_location": "hall"}]}'
    )
    out = ExtractOutput.model_validate_json(raw)
    assert out.time_passed_minutes == 25
    assert isinstance(out.changes[0], MoveSubject)
    with pytest.raises(ValidationError):
        _ = ExtractOutput(time_passed_minutes=-1)


def test_extract_output_rejects_goal_updates_channel() -> None:
    # goal_updates 死通道已移除：目标推进只经 changes 菜单里的 update_goal。
    with pytest.raises(ValidationError):
        _ = ExtractOutput.model_validate_json(
            '{"time_passed_minutes": 5, "goal_updates": [{"name": "甲", "node": "main"}]}'
        )


def test_review_verdict_requires_violations_when_dirty() -> None:
    # 判不 clean 必须给违规原文：无凭据的否决在边界就被拒。
    with pytest.raises(ValidationError):
        _ = ReviewVerdict(clean=False)
    with pytest.raises(ValidationError):
        _ = ReviewVerdict.model_validate_json('{"clean": false, "violations": []}')
    dirty = ReviewVerdict(clean=False, violations=["甲奔出店门：越场", "服务员续水：名单外人物"])
    assert dirty.violations == ["甲奔出店门：越场", "服务员续水：名单外人物"]
    assert ReviewVerdict(clean=True).violations == []
