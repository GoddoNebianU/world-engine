"""模拟机构测试：意图收集、叙事合成、状态提取、编排管线与端到端全链路。"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import pytest

import world_engine.simulation
from world_engine.config import load_config
from world_engine.engine import Engine
from world_engine.errors import EngineAbortedError
from world_engine.events import WorldEvent
from world_engine.prompts import IntentionEntry
from world_engine.schemas import (
    CharacterCard,
    DeliberationOutput,
    DirectorOutput,
    MemoryBatchOutput,
    MemoryNotes,
    MoveSubject,
    WaitSpec,
    WorldTimer,
    WorldTrigger,
)
from world_engine.simulation.extractor import StateExtractor
from world_engine.simulation.intentions import (
    CharacterIntent,
    IntentionBundle,
    IntentionCollector,
    PendingEvent,
)
from world_engine.simulation.models import ExtractOutput, ReviewVerdict, SimulateOutput
from world_engine.simulation.narrator import Narrator
from world_engine.simulation.pipeline import SimulationPipeline
from world_engine.simulation.reviewer import NarrativeReviewer
from world_engine.state import CharacterState, Minutes, WorldState, initial_state

if TYPE_CHECKING:
    from tests.fakes import FakeLLM
    from world_engine.config import WorldConfig
    from world_engine.schemas import StateChange


def _state_with(
    world_config: WorldConfig, timers: list[WorldTimer], triggers: list[WorldTrigger]
) -> WorldState:
    """初始世界（时钟 0）挂上给定定时器与触发器。"""
    state = initial_state(world_config)
    state.timers = timers
    state.world_triggers = triggers
    return state


def test_collect_intents_aggregates_declarations_in_order(world_config: WorldConfig) -> None:
    state = _state_with(world_config, [], [])
    declarations = [
        IntentionEntry(name="甲", intention="环顾房间寻找出口。", speech="有人吗？"),
        IntentionEntry(name="乙", intention="继续喝茶。", carried_for=2),
        IntentionEntry(name="丙", intention="整理茶具。"),
    ]

    bundle = IntentionCollector.collect_intents(state, "room", declarations)

    assert bundle.scene_id == "room"
    assert [(ci.name, ci.intention) for ci in bundle.character_intents] == [
        ("甲", "环顾房间寻找出口。"),
        ("乙", "继续喝茶。"),
        ("丙", "整理茶具。"),
    ]
    # 台词意图随宣言透传进意图束；等待不进聚合——带 wait 的宣言者本拍挂起。
    assert [ci.speech for ci in bundle.character_intents] == ["有人吗？", None, None]
    assert all(ci.wait is None for ci in bundle.character_intents)


def test_collect_intents_due_timer_becomes_pending_event(world_config: WorldConfig) -> None:
    state = _state_with(
        world_config,
        [
            WorldTimer(at=0, text="雨势渐渐转小。", location_id="room"),
            WorldTimer(at=0, text="有人推门进来。", location_id="hall", propagation="loud"),
        ],
        [],
    )

    bundle = IntentionCollector.collect_intents(state, "room", [])

    assert bundle.pending_events == [
        PendingEvent(text="雨势渐渐转小。", location_id="room", source="timer"),
        PendingEvent(text="有人推门进来。", location_id="hall", source="timer", propagation="loud"),
    ]


def test_collect_intents_future_timer_excluded(world_config: WorldConfig) -> None:
    state = _state_with(
        world_config, [WorldTimer(at=30, text="到了打烊时间。", location_id="room")], []
    )

    bundle = IntentionCollector.collect_intents(state, "room", [])

    assert bundle.pending_events == []


def test_collect_intents_all_world_triggers_pending(world_config: WorldConfig) -> None:
    state = _state_with(
        world_config,
        [],
        [
            WorldTrigger(id="t1", text="邮差在大厅敲门。", location_id="hall"),
            WorldTrigger(
                id="t2", kind="speech", subject="甲", text="电话铃响起。", location_id="room"
            ),
        ],
    )

    bundle = IntentionCollector.collect_intents(state, "room", [])

    # 触发器匹配需要事件流，聚合阶段全量放行，命中与否由引擎层落账时判定。
    assert bundle.pending_events == [
        PendingEvent(text="邮差在大厅敲门。", location_id="hall", source="trigger"),
        PendingEvent(text="电话铃响起。", location_id="room", source="trigger"),
    ]


def test_collect_intents_empty_world_yields_empty_pending(world_config: WorldConfig) -> None:
    state = _state_with(world_config, [], [])
    declarations = [IntentionEntry(name="甲", intention="静坐等待。")]

    bundle = IntentionCollector.collect_intents(state, "room", declarations)

    assert bundle.pending_events == []
    assert [ci.name for ci in bundle.character_intents] == ["甲"]


def test_collect_intents_leaves_state_untouched(world_config: WorldConfig) -> None:
    timers = [
        WorldTimer(at=0, text="窗外雷声滚过。", location_id="room"),
        WorldTimer(at=30, text="到了打烊时间。", location_id="hall"),
    ]
    triggers = [WorldTrigger(id="t1", text="电话铃响起。", location_id="room", propagation="loud")]
    state = _state_with(world_config, timers, triggers)
    declarations = [IntentionEntry(name="甲", intention="听雨。")]

    bundle = IntentionCollector.collect_intents(state, "room", declarations)

    # 纯只读聚合：到点定时器不出队、触发器不出队、时钟不动。
    assert state.timers == timers
    assert state.world_triggers == triggers
    assert state.clock == 0
    assert len(bundle.pending_events) == 2


# StateExtractor（Phase 3 状态提取器）


def test_extract_returns_llm_output_with_extract_schema(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    expected = ExtractOutput(
        time_passed_minutes=5,
        changes=[MoveSubject(subject="甲", to_location="hall")],
    )
    fake_llm.enqueue(expected)

    out = anyio.run(StateExtractor(fake_llm).extract, state, "甲端起茶杯一饮而尽，起身走向大厅。")

    assert out is expected
    assert fake_llm.calls == [ExtractOutput]


def test_extract_prompt_carries_narrative_and_state_snapshot(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(ExtractOutput(time_passed_minutes=5, changes=[]))
    narrative = "甲端起茶杯喝了一口，茶还是温的。"

    _ = anyio.run(StateExtractor(fake_llm).extract, state, narrative)

    assert len(fake_llm.calls_with_messages) == 1
    schema, messages = fake_llm.calls_with_messages[0]
    assert schema is ExtractOutput
    user = messages[1][1]
    # user 消息 = 原始状态快照 + 叙事文本。
    assert narrative in user
    assert "甲" in user
    assert "room" in user
    assert "目标甲" in user  # 主线文本
    assert "子甲" in user  # 就绪子目标 id
    assert "茶杯" in user  # 物品
    assert "第1天 21:20" in user  # 当前时钟


def test_extract_prompt_marks_protected_goal(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)
    state.characters["甲"].goal_invincible = True
    fake_llm.enqueue(ExtractOutput(time_passed_minutes=0))

    _ = anyio.run(StateExtractor(fake_llm).extract, state, "甲安静地坐着。")

    message = fake_llm.calls_with_messages[0][1][1][1]
    assert "目标受保护：不可失败/搁置" in message
    assert "不得提交 status 为 failed/suspended" in fake_llm.calls_with_messages[0][1][0][1]


def test_extract_prompt_contains_changes_menu(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(ExtractOutput(time_passed_minutes=0))

    _ = anyio.run(StateExtractor(fake_llm).extract, state, "乙安静地坐着。")

    system = fake_llm.calls_with_messages[0][1][0][1]
    assert "set_attribute" in system
    assert "move" in system


def test_extract_raises_on_llm_format_error(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)

    with pytest.raises(EngineAbortedError, match="提取官"):
        _ = anyio.run(StateExtractor(fake_llm).extract, state, "甲端起茶杯喝了一口。")


def test_extract_empty_narrative_still_calls_llm(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    expected = ExtractOutput(time_passed_minutes=0)
    fake_llm.enqueue(expected)

    out = anyio.run(StateExtractor(fake_llm).extract, state, "")

    assert out is expected
    assert fake_llm.calls == [ExtractOutput]


# Narrator（Phase 2 叙事合成）

_LONG_NARRATIVE = "夜雨敲着窗棂，两人对坐无言，茶凉了半盏，谁也没有先开口。"


def _room_bundle() -> IntentionBundle:
    """一个最小意图束：甲乙各一条意图，无待发生事件。"""
    return IntentionBundle(
        scene_id="room",
        character_intents=[
            CharacterIntent(name="甲", intention="环顾房间寻找出口。"),
            CharacterIntent(name="乙", intention="继续喝茶，观察甲的神色。"),
        ],
        pending_events=[],
    )


def _prompt_of(fake_llm: FakeLLM) -> tuple[str, str]:
    """取 FakeLLM 最近一次调用的（system, user）正文。"""
    _schema, messages = fake_llm.calls_with_messages[-1]
    return messages[0][1], messages[1][1]


def test_narrate_returns_validated_narrative(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    out = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    assert fake_llm.calls == [SimulateOutput]
    assert out is not None
    assert out.narrative == _LONG_NARRATIVE * 20


def test_narrate_system_prompt_covers_required_perspectives(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    system, _user = _prompt_of(fake_llm)
    for keyword in (
        "封闭世界",
        "时序",
        "空间",
        "权力",
        "台词",
        "物理",
        "情绪与心理",
        "节奏",
        "完整",
        "叙事",
    ):
        assert keyword in system


def test_narrate_user_prompt_carries_location_list(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    # 封闭世界铁律的取名边界：全量地点清单（id 与名称）进 user 提示词。
    assert "剧本地点清单" in user
    assert "room：房间" in user
    assert "hall：大厅" in user


def test_narrate_user_prompt_carries_intentions_relations_scene(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    state.relations = {"甲": "乙的旧识，心存芥蒂。", "乙": "甲的旧识，表面客气。"}
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    assert "环顾房间寻找出口。" in user
    assert "心存芥蒂" in user
    assert "一个安静的房间。" in user


def test_narrate_omits_goal_trees_and_story_brief(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    system, user = _prompt_of(fake_llm)
    prompt = system + user
    assert "目标树" not in prompt
    assert "剧情简报" not in prompt
    assert "目标甲" not in prompt  # 他人目标树内容绝不进叙事提示词


def test_narrate_raises_on_llm_format_error(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)

    with pytest.raises(EngineAbortedError, match="叙事者"):
        _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    assert fake_llm.calls == [SimulateOutput]


def test_narrate_user_prompt_carries_pending_events(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    bundle = IntentionBundle(
        scene_id="room",
        character_intents=[CharacterIntent(name="甲", intention="听雨。")],
        pending_events=[
            PendingEvent(text="雨势渐渐转小。", location_id="room", source="timer"),
            PendingEvent(
                text="有人推门进大厅。", location_id="hall", source="timer", propagation="loud"
            ),
        ],
    )

    _ = anyio.run(Narrator(fake_llm).narrate, state, bundle)

    _system, user = _prompt_of(fake_llm)
    assert "雨势渐渐转小。" in user
    assert "有人推门进大厅。" in user


def test_narrate_user_prompt_carries_recent_events(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    recent = [
        WorldEvent(
            start=Minutes(0),
            step=1,
            kind="action",
            owner_name="乙",
            intention="乙想续茶。",
            result="乙给自己续了一杯茶。",
            location_id="room",
        )
    ]

    _ = anyio.run(partial(Narrator(fake_llm).narrate, state, _room_bundle(), recent_events=recent))

    _system, user = _prompt_of(fake_llm)
    assert "乙给自己续了一杯茶。" in user


def test_narrate_skips_relations_block_when_empty(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    assert "角色关系" not in user


def test_narrate_user_prompt_marks_speech_intent(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    bundle = IntentionBundle(
        scene_id="room",
        character_intents=[
            CharacterIntent(name="甲", intention="开口求证。", speech="昨晚的信是你拿的吗？")
        ],
        pending_events=[],
    )

    _ = anyio.run(Narrator(fake_llm).narrate, state, bundle)

    _system, user = _prompt_of(fake_llm)
    assert "昨晚的信是你拿的吗？" in user


def test_narrate_user_prompt_carries_hold_reason(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """留场原因注入场景块：叙事必须围着「走不了」写。"""
    state = initial_state(world_config)
    state.locations["room"].attributes["留场原因"] = "暴雨倾盆，谁也打不到车。"
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    assert "### 留场情形（现实约束）" in user
    assert "暴雨倾盆，谁也打不到车。" in user
    assert "在场人物眼下有无法立刻离开的现实原因" in user


def test_narrate_user_prompt_demands_sparse_scene_explanation(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """无留场原因且人少：提示用环境细节解释冷清，不得自创无名配角。"""
    state = initial_state(world_config)  # room 只有甲乙两人
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    assert "### 现场空旷的交代" in user
    assert "如果场面显得冷清" in user
    assert "不要添写店员、路人或其他客人" in user


def test_narrate_sparse_note_absent_with_hold_reason_or_crowd(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """有留场原因或人数超过两人时不再提示空场交代。"""
    state = initial_state(world_config)
    state.locations["room"].attributes["留场原因"] = "暴雨倾盆，谁也打不到车。"
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())
    assert "### 现场空旷的交代" not in _prompt_of(fake_llm)[1]

    crowd = initial_state(world_config)
    crowd.characters["丙"] = CharacterState(
        card=CharacterCard(name="丙", persona="测试角色丙。"),
        goal_tree=crowd.characters["乙"].goal_tree,
        location_id="room",
        retirable=True,
    )
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    _ = anyio.run(Narrator(fake_llm).narrate, crowd, _room_bundle())
    assert "### 现场空旷的交代" not in _prompt_of(fake_llm)[1]


def test_narrate_closed_world_rule_allows_in_list_transitions(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """叙事铁律与审校同口径：清单内转场合法，清单外空间照禁。"""
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))

    _ = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle())

    system, _user = _prompt_of(fake_llm)
    assert "动身前往或抵达清单内的地点属于正常转场" in system
    assert "镜头也不能跟出清单范围" in system


# SimulationPipeline（编排门面）


def test_pipeline_run_consumes_queue_in_order_and_assembles_result(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    fake_llm.enqueue(ReviewVerdict(clean=True, violations=[]))
    expected_changes: list[StateChange] = [MoveSubject(subject="甲", to_location="hall")]
    fake_llm.enqueue(ExtractOutput(time_passed_minutes=12, changes=expected_changes))

    result = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    assert result.narrative == _LONG_NARRATIVE * 20
    assert result.time_passed_minutes == 12
    assert result.changes == expected_changes
    # 按序消费：先叙事合成，审校与提取同 task group 并行发起（审校先于提取）。
    assert fake_llm.calls == [SimulateOutput, ReviewVerdict, ExtractOutput]


def test_pipeline_run_aborts_when_narration_fails(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    # SimulateOutput 桶空 → 叙事失败，整局立即终止：不发起提取调用。

    with pytest.raises(EngineAbortedError, match="叙事者"):
        _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    assert fake_llm.calls == [SimulateOutput]


# NarrativeReviewer（叙事审校官）


def test_reviewer_prompt_carries_roster_locations_and_marker(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(ReviewVerdict(clean=True, violations=[]))
    narrative = "甲与乙对坐喝茶，谁也没有说话。" * 30

    _ = anyio.run(NarrativeReviewer(fake_llm).review, state, _room_bundle(), narrative)

    system, user = _prompt_of(fake_llm)
    assert "只负责检查违规，不负责改写正文" in system
    assert "名单外人物" in system  # 审查项：无名配角登场即违规
    assert "离开当前场景后镜头一路跟到清单外的空间" in system  # 越场判罚
    assert "剧本地点清单" in user
    assert "- ★ room：房间" in user  # 当前场景标记
    assert "- hall：大厅" in user
    assert "甲、乙" in user  # 在场角色名单
    assert narrative in user  # 叙事全文受审
    assert "环顾房间寻找出口。" in user  # 本拍宣言作背景参照


def test_reviewer_raises_on_llm_failure(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)

    with pytest.raises(EngineAbortedError, match="审校官"):
        _ = anyio.run(NarrativeReviewer(fake_llm).review, state, _room_bundle(), "正文。")


def test_reviewer_prompt_allows_in_list_transitions(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """多地点世界：清单内目的地的动身与抵达不算越场（转场由提取落账）。"""
    state = initial_state(world_config)  # room + hall 两地点
    fake_llm.enqueue(ReviewVerdict(clean=True, violations=[]))

    _ = anyio.run(NarrativeReviewer(fake_llm).review, state, _room_bundle(), "正文。")

    system, _user = _prompt_of(fake_llm)
    assert "如果目的地在剧本地点清单之内，角色动身离开或抵达都属于正常转场" in system
    assert "在只有一个地点的世界里，任何离开当前地点的行为都会指向清单之外" in system
    assert "宁可放过疑似情况也不要凭空臆测" in system  # 无凭据的否决不受欢迎


def test_reviewer_prompt_single_location_world_still_blocks_leaving(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """单地点世界：离开即清单外仍拦——留场要素或剧终是唯一解。"""
    single = world_config.model_copy(update={"locations": [world_config.locations[0]]})
    state = initial_state(single)
    fake_llm.enqueue(ReviewVerdict(clean=True, violations=[]))

    _ = anyio.run(NarrativeReviewer(fake_llm).review, state, _room_bundle(), "正文。")

    system, user = _prompt_of(fake_llm)
    assert "任何离开当前地点的行为都会指向清单之外，一律按违规拦截" in system
    assert "- ★ room：房间" in user
    assert "hall" not in user  # 清单只剩本场景，离开没有合法去处


def test_narrator_rewrite_prompt_carries_violations(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    draft = _LONG_NARRATIVE * 20
    violations = ["服务员上前续水：名单外人物", "镜头跟到大厅：越场"]

    out = anyio.run(partial(Narrator(fake_llm).rewrite, state, _room_bundle(), draft, violations))

    assert out is not None
    system, user = _prompt_of(fake_llm)
    assert "叙事要求" in system  # 复用叙事合成提示词骨架
    assert "### 上一稿违规清单" in user
    assert "服务员上前续水：名单外人物" in user
    assert draft in user
    assert "重写要求" in user


# 审校否决回路：乐观并行 → 否决 → 重写 → 复审 → 重提取


def test_pipeline_veto_rewrites_rechecks_and_reextracts(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    dirty = "服务员给两人续了水，甲与乙各自出神。" * 30
    clean = "甲与乙对坐无言，各自拢着茶杯出神，谁也没有先开口。" * 30
    optimistic = ExtractOutput(
        time_passed_minutes=5, changes=[MoveSubject(subject="甲", to_location="hall")]
    )
    fake_llm.enqueue(SimulateOutput(narrative=dirty))
    veto = ReviewVerdict(clean=False, violations=["服务员给两人续了水：名单外人物"])
    fake_llm.enqueue(veto)
    fake_llm.enqueue(optimistic)  # 乐观提取并行发起，否决后弃用
    fake_llm.enqueue(SimulateOutput(narrative=clean))
    fake_llm.enqueue(ReviewVerdict(clean=True, violations=[]))
    fake_llm.enqueue(ExtractOutput(time_passed_minutes=3))

    result = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    assert fake_llm.calls == [
        SimulateOutput,
        ReviewVerdict,
        ExtractOutput,  # 乐观提取确实消费了（零延迟并行路径）
        SimulateOutput,  # 重写
        ReviewVerdict,  # 机械复审
        ExtractOutput,  # 对重写稿重新提取
    ]
    assert result.narrative == clean
    assert result.time_passed_minutes == 3  # 时长来自重提取，不是被弃的乐观提取
    assert result.changes == []  # 乐观提取的移动变更被丢弃


def test_pipeline_rewrite_still_dirty_aborts(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    fake_llm.enqueue(ReviewVerdict(clean=False, violations=["服务员续水：名单外人物"]))
    fake_llm.enqueue(ExtractOutput(time_passed_minutes=5))
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    fake_llm.enqueue(ReviewVerdict(clean=False, violations=["重写仍有服务员"]))

    with pytest.raises(EngineAbortedError, match="重写后仍未通过审校"):
        _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())


def test_pipeline_review_failure_aborts_without_rewrite(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    # 审校桶空＝调用失败：直接终止整局，不进重写回路（重写桶不被动用）。
    fake_llm.enqueue(SimulateOutput(narrative=_LONG_NARRATIVE * 20))
    fake_llm.enqueue(ExtractOutput(time_passed_minutes=5))

    with pytest.raises(EngineAbortedError, match="审校官"):
        _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    assert fake_llm.calls == [SimulateOutput, ReviewVerdict, ExtractOutput]
    assert fake_llm.calls.count(SimulateOutput) == 1  # 未进入重写回路


def test_simulation_package_exports_pipeline_and_bundle() -> None:
    """公共 API：SimulationPipeline 与 IntentionBundle 从包根可导入。"""
    pkg = world_engine.simulation

    assert pkg.SimulationPipeline is SimulationPipeline
    assert pkg.IntentionBundle is IntentionBundle


# 端到端全链路（真实剧本加载 → 引擎两拍 → 落账与派生）

_HALL_NARRATIVE = (
    "丹妮莉丝把宝石箱往桌前推了半寸，开口便说要拿它换三人一冬的食宿。珊莎没有立刻答，"
    "她绕着箱子走了半圈，问船在哪儿搁浅、随从几人、路上走了多久。火炉里的柴爆了一声，"
    "银发女人答得有条不紊，每句话都留着退路。丹妮莉丝心里清楚，这位史塔克小姐的每一个"
    "问题都在称她的分量——箱子是筹码也是破绽，话说得越满，价钱就被压得越低；她把语气放"
    "得像谈一笔寻常买卖，指尖却始终搭在箱盖的铜扣上没有离开。珊莎一面问，一面在心里把"
    "这桩交换翻来覆去地掂量：留下，是白得一箱金器还是引狼入室；送走，北境的冬天会不会"
    "记仇。她又想起父亲在世时说过的老话——临冬城的屋檐底下不养闲人，也不亏待客人；可"
    "眼前这个女人既不是闲人，也不像客人，倒像一场提前到了门口的雪。她问到了随从的名字、"
    "船上水手的下落，甚至问那只箱子最沉的时候要几个人抬。丹妮莉丝一一答了，答到骑士的"
    "名字时语速慢了半拍——那是她唯一没有彩排过的一句。窗外的雪下得更密，仆役们开始擦拭"
    "长桌，等着七点的晚宴开席。两人隔着火炉各怀心思，谁也没有先亮底牌，大厅里只剩柴火"
    "偶尔的爆响和银器轻轻相碰的声音。珊莎吩咐把靠炉子的第三张椅子擦出来——先摆下座次，"
    "再谈去留；丹妮莉丝微微欠身谢过，心里明白这一椅之礼，比任何一句盘问都更接近答复。"
)
_GODSWOOD_NARRATIVE = (
    "琼恩在鱼梁木前的石阶上又坐了片刻，把那封捏皱的信重新折好塞进怀里。雪落在肩甲上，"
    "他没有掸。巡逻记录上的三行字他已在马背上背熟：一处、两处、三处，人都没了——这话"
    "该怎么对珊莎开口，他想了一路也没想好。说轻了，她不会信；说重了，她一夜都睡不成。"
    "他在心里把话头换了七八种，每一种都在「三处村落」四个字前面停住。片刻后他站起身，"
    "把马缰交给门口的哨兵，独自朝大厅的灯火走去。守夜人的巡逻记录还捏在手里，纸边被雪"
    "浸软了。神木林静得只剩风声，鱼梁木的白干在暮色里像一根骨头，树皮上那张刻出来的"
    "长脸望着湖面，像也在等一个说法。他推门进去时，暖气扑面而来，珊莎和银发女人的谈话"
    "正停在半截——两双眼睛同时转向门口，他把到了嘴边的话又咽了回去，先立定了，等妹妹"
    "示意他再开口。火光把他的影子拉得很长，长桌尽头那箱没谈完的金器还开着盖，他闻到擦"
    "桌子用的蜡和一点没散尽的酒气。他在门口顿了顿，把湿透的手套摘下来夹在腋下——守夜人"
    "总司令不该像个闯进宴席的哨兵。走廊的风从背后灌进来，吹得烛火矮了一截又立起来。"
    "珊莎看清是他，眉梢松了一瞬，又立刻端平了；那一瞬琼恩看在眼里，心里某个绷了一路的"
    "地方轻轻落了地。雪水顺着披风下摆滴在门槛上，很快积成一小片深色。"
)


def test_end_to_end_simulation_pipeline(fake_llm: FakeLLM) -> None:
    """加载初雪与来客 → FakeLLM 全链路 2 拍 → 叙事落账与变更生效。"""
    config = load_config(Path(__file__).parents[1] / "configs" / "初雪与来客.json")

    # 三棵树都无子目标：立法强制首拆台阶，deliberation 各带两条（缺省会定向重试）。
    def _canned(text: str) -> list[str]:
        return [f"{text}：先探明局面。", f"{text}：再落定行动。"]

    # 第 1 拍（18:35）：神木林琼恩宣言等待挂起；大厅丹妮+珊莎全链路。
    # 想法按（地点序、名字序）消费：琼恩（godswood）→ 丹妮 → 珊莎（hall）。
    fake_llm.enqueue(
        DeliberationOutput(
            thoughts="消息不好开口，得先把话在心里过一遍。在神木林再坐几分钟，想清楚了再进厅。",
            intention="在神木林静坐片刻，把要说的话想清楚。",
            wait=WaitSpec(until_offset=5),
            new_subgoals=_canned("琼恩"),
        )
    )
    fake_llm.enqueue(
        DeliberationOutput(
            thoughts="这位史塔克小姐在打量我，也在打量那口箱子。先亮出交换的诚意。",
            intention="向珊莎提出以宝石箱换三人过冬的食宿。",
            new_subgoals=_canned("丹妮"),
        )
    )
    fake_llm.enqueue(
        DeliberationOutput(
            thoughts="她站得太直，不像逃难的。晚宴前得弄清她的底细。",
            intention="试探银发女人的来意与底细。",
            new_subgoals=_canned("珊莎"),
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative=_HALL_NARRATIVE))
    fake_llm.enqueue(ReviewVerdict(clean=True, violations=[]))
    fake_llm.enqueue(ExtractOutput(time_passed_minutes=10))
    fake_llm.enqueue(
        MemoryBatchOutput(
            entries=[
                MemoryNotes(name="珊莎史塔克", notes=["银发女人提出以宝石箱换食宿。"]),
                MemoryNotes(name="丹妮莉丝坦格利安", notes=["已亮出交换的诚意。"]),
            ]
        )
    )

    # 第 2 拍（18:40）：琼恩等待到期唤醒，神木林全链路；提取的移动变更走唯一准入门。
    fake_llm.enqueue(
        DeliberationOutput(
            thoughts="话想好了。走进大厅，把巡逻记录当面交给珊莎。",
            intention="走进大厅，把巡逻记录当面交给珊莎。",
            new_subgoals=_canned("琼恩"),
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative=_GODSWOOD_NARRATIVE))
    fake_llm.enqueue(ReviewVerdict(clean=True, violations=[]))
    fake_llm.enqueue(
        ExtractOutput(
            time_passed_minutes=8,
            changes=[MoveSubject(subject="琼恩雪诺", to_location="hall")],
        )
    )
    fake_llm.enqueue(
        MemoryBatchOutput(entries=[MemoryNotes(name="琼恩雪诺", notes=["起身走向大厅。"])])
    )
    fake_llm.enqueue(DirectorOutput())  # every=2：第 2 拍导演评估（判定＋张力＋纠偏）

    engine = Engine(config, fake_llm)
    anyio.run(engine.run, 2)

    # 叙事落账：每拍一条 narrative 事件（在场宣言作意图、正文作结果）；
    # 立法台阶各拍随变更阶段铸里程碑：拍1 丹妮+珊莎各两条、拍2 琼恩两条。
    narratives = [event for event in engine.events() if event.kind == "narrative"]
    assert [(e.location_id, e.start) for e in narratives] == [("hall", 0), ("godswood", 5)]
    assert len(engine.events()) == 8
    assert narratives[0].intention == (
        "丹妮莉丝坦格利安：向珊莎提出以宝石箱换三人过冬的食宿。；珊莎史塔克：试探银发女人的来意与底细。"
    )
    assert narratives[0].result == _HALL_NARRATIVE
    assert narratives[1].intention == "琼恩雪诺：走进大厅，把巡逻记录当面交给珊莎。"
    assert narratives[1].result == _GODSWOOD_NARRATIVE
    assert [sub.id for sub in engine.state().characters["琼恩雪诺"].goal_tree.subs] == [
        "台阶1",
        "台阶2",
    ]

    # 变更生效：提取的移动经唯一准入门落账，琼恩进了大厅；时钟 18:35 → 18:45。
    state = engine.state()
    assert state.characters["琼恩雪诺"].location_id == "hall"
    assert state.clock == 10
    assert state.format_clock() == "第1天 18:45"
