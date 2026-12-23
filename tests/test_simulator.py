"""模拟机构测试：意图收集、场景裁决、正文渲染、编排管线与端到端全链路。"""

from __future__ import annotations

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
    DeliberationOutput,
    DirectorOutput,
    MoveSubject,
    WaitSpec,
)
from world_engine.simulation.intentions import (
    IntentionBundle,
)
from world_engine.simulation.models import SceneDecision, SimulateOutput
from world_engine.simulation.narrator import Narrator
from world_engine.simulation.pipeline import SimulationPipeline
from world_engine.state import Minutes, initial_state

if TYPE_CHECKING:
    from tests.fakes import FakeLLM
    from world_engine.config import WorldConfig


# Narrator（Phase 2 叙事合成）

_NARRATIVE = "夜雨敲着窗棂，两人对坐无言，茶凉了半盏，谁也没有先开口。"


def _room_bundle() -> IntentionBundle:
    """一个最小意图束：甲乙各一条意图，无待发生事件。"""
    return IntentionBundle(
        scene_id="room",
        character_intents=[
            IntentionEntry(name="甲", intention="环顾房间寻找出口。"),
            IntentionEntry(name="乙", intention="继续喝茶，观察甲的神色。"),
        ],
    )


def _prompt_of(fake_llm: FakeLLM) -> tuple[str, str]:
    """取 FakeLLM 最近一次调用的（system, user）正文。"""
    _schema, messages = fake_llm.calls_with_messages[-1]
    return messages[0][1], messages[1][1]


def test_narrate_returns_validated_narrative(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SimulateOutput(narrative=_NARRATIVE))

    out = anyio.run(Narrator(fake_llm).narrate, state, _room_bundle(), "公开事实。")

    assert fake_llm.calls == [SimulateOutput]
    assert out is not None
    assert out.narrative == _NARRATIVE


def test_decision_system_prompt_covers_required_perspectives(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    system, _user = _prompt_of(fake_llm)
    assert "封闭世界" in system
    assert "不要复述宣言" in system
    assert "500" not in system


def test_decision_user_prompt_carries_location_list(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    # 封闭世界铁律的取名边界：全量地点清单（id 与名称）进 user 提示词。
    assert "剧本地点清单" in user
    assert "room：房间" in user
    assert "hall：大厅" in user


def test_decision_user_prompt_carries_intentions_relations_scene(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    state.relations = {"甲": "乙的旧识，心存芥蒂。", "乙": "甲的旧识，表面客气。"}
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    assert "环顾房间寻找出口。" in user
    assert "心存芥蒂" in user
    assert "一个安静的房间。" in user


def test_decision_omits_goal_trees_and_story_brief(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    system, user = _prompt_of(fake_llm)
    prompt = system + user
    assert "目标树" not in prompt
    assert "剧情简报" not in prompt
    assert "目标甲" not in prompt  # 他人目标树内容绝不进叙事提示词


def test_decision_raises_on_llm_format_error(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    state = initial_state(world_config)

    with pytest.raises(EngineAbortedError, match="裁决者"):
        _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    assert fake_llm.calls == [SceneDecision]


def test_decision_user_prompt_carries_recent_events(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))
    recent = [
        WorldEvent(
            start=Minutes(0),
            end=None,
            step=1,
            kind="action",
            owner_name="乙",
            intention="乙想续茶。",
            result="乙给自己续了一杯茶。",
            prose=None,
            effects=[],
            lines=[],
            speakers=[],
            location_id="room",
            influenced_names=[],
            visibility="public",
            propagation="normal",
            goal_node=None,
            present_names=["甲", "乙"],
            nearby_names=[],
        )
    ]

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, IntentionBundle("room", [], recent))

    _system, user = _prompt_of(fake_llm)
    assert "乙给自己续了一杯茶。" in user


def test_decision_skips_relations_block_when_empty(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    assert "角色关系" not in user


def test_decision_user_prompt_marks_speech_intent(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    state = initial_state(world_config)
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))
    bundle = IntentionBundle(
        scene_id="room",
        character_intents=[
            IntentionEntry(name="甲", intention="开口求证。", speech="昨晚的信是你拿的吗？")
        ],
    )

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, bundle)

    _system, user = _prompt_of(fake_llm)
    assert "昨晚的信是你拿的吗？" in user


def test_decision_user_prompt_carries_hold_reason(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """留场原因注入场景块：叙事必须围着「走不了」写。"""
    state = initial_state(world_config)
    state.locations["room"].attributes["留场原因"] = "暴雨倾盆，谁也打不到车。"
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    _system, user = _prompt_of(fake_llm)
    assert "### 留场情形（现实约束）" in user
    assert "暴雨倾盆，谁也打不到车。" in user
    assert "在场人物眼下有无法立刻离开的现实原因" in user


def test_decision_closed_world_rule_allows_in_list_transitions(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """叙事铁律与裁决同口径：清单内转场合法，清单外空间照禁。"""
    state = initial_state(world_config)
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))

    _ = anyio.run(SimulationPipeline(fake_llm).run, state, _room_bundle())

    system, _user = _prompt_of(fake_llm)
    assert "镜头停在本场景边界" in system
    assert "不要描写抵达目标场景之后的事" in system
    assert "清单外地点一律不出场" in system


def test_simulation_package_exports_pipeline_and_bundle() -> None:
    """公共 API：SimulationPipeline 与 IntentionBundle 从包根可导入。"""
    pkg = world_engine.simulation

    assert pkg.SimulationPipeline is SimulationPipeline
    assert pkg.IntentionBundle is IntentionBundle


# 端到端全链路（真实剧本加载 → 引擎两拍 → 落账与派生）

_HALL_NARRATIVE = "丹妮莉丝在地图旁摊开旧契。珊莎问她每辆车装了多少袋粮。"
_GODSWOOD_NARRATIVE = "琼恩收起巡逻记录，走进大厅。"


def test_end_to_end_simulation_pipeline(fake_llm: FakeLLM) -> None:
    """加载初雪与来客 → FakeLLM 全链路 2 拍 → 叙事落账与变更生效。"""
    config = load_config(Path(__file__).parents[1] / "configs" / "初雪与来客.json")

    # 第 1 拍（18:35）：神木林琼恩宣言等待挂起；大厅丹妮+珊莎全链路。
    # 想法按（地点序、名字序）消费：琼恩（godswood）→ 丹妮 → 珊莎（hall）。
    fake_llm.enqueue(
        DeliberationOutput(
            thoughts="记录冻在一起了，得先分开，找出断桥那张。",
            intention="等纸张解冻再进大厅。",
            wait=WaitSpec(until_offset=5),
        )
    )
    fake_llm.enqueue(
        DeliberationOutput(
            thoughts="先让珊莎认清旧契上的狼印。",
            intention="向珊莎出示旧契，请调十二匹马。",
        )
    )
    fake_llm.enqueue(
        DeliberationOutput(
            thoughts="要是留下几车粮，我得知道干仓放不放得下。",
            intention="问清每车的粮袋数。",
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative=_HALL_NARRATIVE))
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=10))

    # 第 2 拍（18:40）：琼恩等待到期唤醒，神木林全链路；裁决的移动变更走唯一准入门。
    fake_llm.enqueue(
        DeliberationOutput(
            thoughts="找到断桥那张了。走进大厅，把巡逻记录当面交给珊莎。",
            intention="走进大厅，把巡逻记录当面交给珊莎。",
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative=_GODSWOOD_NARRATIVE))
    fake_llm.enqueue(
        SceneDecision(
            lines=[],
            time_passed_minutes=8,
            changes=[MoveSubject(subject="琼恩雪诺", to_location="hall")],
        )
    )
    fake_llm.enqueue(DirectorOutput())  # every=2：第 2 拍导演评估（判定＋张力＋纠偏）

    engine = Engine(config, fake_llm)
    anyio.run(engine.run, 2)

    # 叙事落账：每拍一条 narrative 事件（在场宣言作意图、正文作结果）；
    # 剧本已预设步骤。抵达大厅不能代表交付巡逻记录。
    narratives = [event for event in engine.events() if event.kind == "narrative"]
    assert [(e.location_id, e.start) for e in narratives] == [("hall", 0), ("godswood", 5)]
    arrivals = [event for event in engine.events() if event.kind == "action"]
    assert len(arrivals) == 1
    assert "琼恩雪诺" in arrivals[0].result
    assert arrivals[0].location_id == "hall"
    assert len(engine.events()) == 3
    assert narratives[0].intention == (
        "丹妮莉丝坦格利安：向珊莎出示旧契，请调十二匹马。；珊莎史塔克：问清每车的粮袋数。"
    )
    assert narratives[0].prose == _HALL_NARRATIVE
    assert narratives[1].intention == "琼恩雪诺：走进大厅，把巡逻记录当面交给珊莎。"
    assert narratives[1].prose == _GODSWOOD_NARRATIVE
    assert [sub.id for sub in engine.state().characters["琼恩雪诺"].goal_tree.subs] == [
        "台阶1",
        "台阶2",
        "台阶3",
    ]

    # 变更生效：裁决的移动经唯一准入门落账，琼恩进了大厅；时钟 18:35 → 18:45。
    state = engine.state()
    assert state.characters["琼恩雪诺"].location_id == "hall"
    assert state.clock == 10
    assert state.format_clock() == "第1天 18:45"
