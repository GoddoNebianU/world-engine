"""LLM 输出数据模型与目标树值对象的边界契约测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from world_engine.schemas import (
    DeliberationOutput,
    DirectorOutput,
    GoalProgress,
    GoalTree,
    IntentCorrection,
    MainGoal,
    Speech,
    SpeechCheck,
    SubGoal,
    UpdateGoal,
    WaitSpec,
)


def test_director_output_keeps_corrections_and_ignores_probes() -> None:
    raw = (
        '{"progress": [{"name": "甲", "node": "子甲", "note": "起步"}], '
        '"tension": 30, '
        '"corrections": [{"name": "乙", "directive": "翻查台账。", "reason": "闲聊"}], '
        '"intervention": "闭馆广播。", '
        '"new_location": {"kind": "spawn_location", "card":'
        ' {"id": "rooftop", "name": "天台", "description": "夜风很大。"}}}'
    )
    out = DirectorOutput.model_validate_json(raw)
    assert out.tension == 30
    assert out.progress == [GoalProgress(name="甲", node="子甲", note="起步")]
    assert out.corrections == [IntentCorrection(name="乙", directive="翻查台账。")]
    # 模型自发附加的探针键在边界 ignore，一件不保留。
    assert set(out.model_dump()) == {"progress", "tension", "corrections"}


def test_intent_correction_requires_non_empty_directive() -> None:
    with pytest.raises(ValidationError):
        _ = IntentCorrection(name="甲", directive="")
    assert DirectorOutput().corrections == []  # 空列表＝全部对齐


def test_thoughts_reject_over_limit() -> None:
    with pytest.raises(ValidationError):
        _ = DeliberationOutput(thoughts="长" * 601, intention="做。")
    assert DeliberationOutput(thoughts="短。", intention="做。").thoughts == "短。"


def test_update_goal_requires_at_least_one_field() -> None:
    with pytest.raises(ValidationError):
        _ = UpdateGoal(subject="甲")


def test_goal_tree_rejects_duplicate_and_dangling_subgoals() -> None:
    with pytest.raises(ValidationError):
        _ = GoalTree(
            main=MainGoal(text="主线"),
            subs=[SubGoal(id="a", text="一"), SubGoal(id="a", text="二")],
        )
    with pytest.raises(ValidationError):
        _ = GoalTree(
            main=MainGoal(text="主线"),
            subs=[SubGoal(id="a", text="一", requires=["ghost"])],
        )


def test_goal_tree_ready_follows_dependencies() -> None:
    tree = GoalTree(
        main=MainGoal(text="主线"),
        subs=[
            SubGoal(id="a", text="并行分支"),
            SubGoal(id="b", text="串行分支", requires=["a"]),
            SubGoal(id="c", text="另一并行分支"),
        ],
    )
    assert [sub.id for sub in tree.ready()] == ["a", "c"]
    assert [sub.id for sub in tree.blocked()] == ["b"]
    done = tree.model_copy(
        update={"subs": [SubGoal(id="a", text="并行分支", status="completed"), *tree.subs[1:]]}
    )
    assert [sub.id for sub in done.ready()] == ["b", "c"]


def test_wait_spec_defaults_and_offset_bounds() -> None:
    wait = WaitSpec()
    assert wait.kind == "any"  # 类别缺省 any
    assert wait.location is None
    assert wait.subject is None
    assert wait.until_offset is None
    with pytest.raises(ValidationError):
        _ = WaitSpec(until_offset=1441)  # 超出一天上限拒收
    with pytest.raises(ValidationError):
        _ = WaitSpec(until_offset=0)  # 下界 1


def test_deliberation_output_parses_wait() -> None:
    raw = (
        '{"thoughts": "他该到了。", "intention": "靠在门边等乙来。", '
        '"wait": {"kind": "action", "subject": "乙", "until_offset": 30}}'
    )
    out = DeliberationOutput.model_validate_json(raw)
    assert out.wait is not None
    assert out.wait.kind == "action"
    assert out.wait.subject == "乙"
    assert out.wait.until_offset == 30


def test_deliberation_output_speech_defaults_none_and_parses() -> None:
    out = DeliberationOutput(thoughts="想着。", intention="做着。")
    assert out.speech is None
    spoken = DeliberationOutput.model_validate_json(
        '{"thoughts": "想着。", "intention": "做着。", "speech": "你来了。"}'
    )
    assert spoken.speech == "你来了。"


def test_deliberation_output_rejects_unknown_wait_kind() -> None:
    with pytest.raises(ValidationError):
        _ = DeliberationOutput.model_validate_json(
            '{"thoughts": "想着。", "intention": "等着。", "wait": {"kind": "move"}}'
        )


def test_speech_check_requires_topic_or_terms_and_loads_legacy_terms() -> None:
    with pytest.raises(ValidationError):
        _ = SpeechCheck(speaker="甲", audience="乙", act="state")
    assert (
        SpeechCheck(speaker="甲", audience="乙", act="state", topic="钥匙在哪", terms=[]).topic
        == "钥匙在哪"
    )
    legacy = SpeechCheck.model_validate_json(
        '{"kind":"speech","speaker":"甲","audience":"乙","act":"ask","terms":["钥匙"]}'
    )
    assert legacy.topic == ""
    assert legacy.terms == ["钥匙"]


def test_speech_legacy_listener_maps_to_addressee_and_visibility() -> None:
    private = Speech.model_validate_json(
        '{"speaker":"甲","listener":"乙","text":"私下说。","act":"state"}'
    )
    assert private.addressee == "乙"
    assert private.visibility == "private"
    assert '"listener"' not in private.model_dump_json()
    public = Speech.model_validate_json(
        '{"speaker":"甲","listener":null,"text":"公开说。","act":"state"}'
    )
    assert public.addressee is None
    assert public.visibility == "public"
    assert '"listener"' not in public.model_dump_json()
