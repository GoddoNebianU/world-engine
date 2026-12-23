"""一致性回归：离场状态、事件发生时冻结听众、同拍确定性与准入重写。"""

from __future__ import annotations

import json
from functools import partial
from typing import TYPE_CHECKING, cast

import anyio
import pytest
from pydantic import BaseModel

from world_engine.config import (
    CharacterSpec,
    DirectorSettings,
    DynamicsSettings,
    ItemSpec,
    LocationSpec,
    MemorySettings,
    WorldConfig,
)
from world_engine.engine import Engine
from world_engine.errors import EngineAbortedError
from world_engine.events import EventLog, WorldEvent, event_visible_to
from world_engine.injection import Injected, UnknownCharacter
from world_engine.legislation import mint_legislation
from world_engine.schemas import (
    CharacterCard,
    DeliberationOutput,
    DepartSubject,
    DirectorOutput,
    GoalStep,
    GoalTree,
    LocationCard,
    MainGoal,
    MoveSubject,
    RemoveItem,
    RetireCharacter,
    ReturnSubject,
    SetMainline,
    SpeechCheck,
    StoryPlan,
    StorytellerCard,
    SubGoal,
    Worldview,
)
from world_engine.simulation.models import SceneDecision, SimulateOutput, Speech
from world_engine.state import (
    Applied,
    Minutes,
    Rejected,
    StandingIntention,
    WaitingState,
    initial_state,
)
from world_engine.store import RunMeta, RunStore

if TYPE_CHECKING:
    from pathlib import Path

    from tests.fakes import FakeLLM
    from world_engine.llm import Messages
    from world_engine.schemas import SceneChange


def _deliberation(intention: str) -> DeliberationOutput:
    """构造带默认子目标台阶的预置思考输出。"""
    return DeliberationOutput(
        thoughts="继续观察。",
        intention=intention,
        horizon_minutes=15,
        targets=[],
        new_subgoals=[
            GoalStep(
                text="先迈出一步。",
                check=SpeechCheck(
                    speaker="甲", audience="乙", act="ask", topic="时间", terms=["时间"]
                ),
            )
        ],
    )


def _enqueue_beat(
    fake: FakeLLM,
    intentions: dict[str, str],
    narrative: str,
    *,
    changes: tuple[SceneChange, ...] = (),
    time_passed: int = 5,
) -> None:
    """按姓名码点顺序预置单场景一拍的完整响应队列。"""
    for name in sorted(intentions):
        fake.enqueue(_deliberation(intentions[name]))
    fake.enqueue(SimulateOutput(narrative=narrative))
    fake.enqueue(SceneDecision(lines=[], time_passed_minutes=time_passed, changes=list(changes)))
    fake.enqueue(DirectorOutput())


def _make_store(tmp_path: Path) -> RunStore:
    store = RunStore.create(tmp_path, "run1")
    store.save_meta(
        RunMeta(run_name="run1", config_path=str(tmp_path / "cfg.json"), created_at="t0")
    )
    return store


# ---------------------------------------------------------------------------
# 暂时离场与回场


def test_depart_state_validation_preserves_goal_and_hides_away() -> None:
    state = initial_state(_two_scene_world())
    jia = state.characters["甲"]
    assert state.apply_change(DepartSubject(subject="甲", destination_note="去车道。")) == Applied(
        "depart 甲 @ room"
    )
    assert not jia.is_present
    assert jia.last_location_id == "room"
    assert jia.departed_at == 0
    assert jia.depart_note == "去车道。"
    assert "甲" not in {c.name for c in state.characters_at("room")}
    assert "茶杯" not in {i.name for i in state.items_at("room")}  # 持有物跟随离场者
    assert state.items["茶杯"].holder == "甲"
    assert state.characters_at("room") == []
    assert isinstance(state.apply_change(MoveSubject(subject="茶杯", to_location="room")), Rejected)
    assert isinstance(state.apply_change(RemoveItem(subject="茶杯")), Rejected)
    assert isinstance(state.apply_change(DepartSubject(subject="甲")), Rejected)
    assert isinstance(
        state.apply_change(ReturnSubject(subject="甲", location_id="nowhere")), Rejected
    )
    assert isinstance(state.apply_change(ReturnSubject(subject="甲", location_id="room")), Applied)
    assert jia.is_present
    assert jia.departed_at is None
    assert jia.depart_note is None
    assert state.items["茶杯"].location_id == "room"
    assert isinstance(state.apply_change(ReturnSubject(subject="甲", location_id="room")), Rejected)


def test_depart_clears_plans_waits_directives_but_keeps_goal_and_memories() -> None:
    state = initial_state(_two_scene_world())
    jia = state.characters["甲"]
    jia.standing = StandingIntention(text="继续喝茶。", born=Minutes(0), horizon=Minutes(15))
    jia.waiting = WaitingState(kind="any", until=Minutes(10))
    jia.directive = "导演纠偏。"
    old_memories = list(jia.memories)
    old_goal = jia.goal_tree
    assert isinstance(state.apply_change(DepartSubject(subject="甲")), Applied)
    assert jia.standing is None
    assert jia.waiting is None
    assert jia.directive is None
    assert jia.goal_tree == old_goal
    assert jia.memories == old_memories


def test_depart_is_not_permanent_retirement() -> None:
    state = initial_state(_two_scene_world())
    state.characters["甲"].retirable = False
    state.characters["甲"].goal_tree = GoalTree(
        main=MainGoal(text="目标甲", status="suspended", note="暂歇。"),
        subs=state.characters["甲"].goal_tree.subs,
    )
    assert isinstance(state.apply_change(DepartSubject(subject="甲")), Applied)
    assert "甲" in state.characters  # 临时离场不删除角色档案
    assert isinstance(state.apply_change(RetireCharacter(subject="甲")), Rejected)


def test_depart_and_return_flow_blocks_retroactive_perception(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    assert isinstance(engine.inject("甲", "玩家让甲离开。"), Injected)
    _enqueue_beat(
        fake_llm,
        intentions={"乙": "乙在房间里发呆。"},
        narrative="甲拿起茶杯走向门口，离开了房间。",
        changes=(DepartSubject(subject="甲", destination_note="去车道。"),),
    )
    anyio.run(engine.advance)
    state = engine.state()
    jia = state.characters["甲"]
    assert jia.presence == "away"
    assert "甲" not in {c.name for c in state.characters_at("room")}
    assert "茶杯" not in {i.name for i in state.items_at("room")}
    assert len(jia.memories) == 1  # 离场拍已见事实进入记忆
    assert jia.goal_tree.main.text == "目标甲"

    # 离场后连续一拍：不出现在场景、不产生宣言、不收到新现场记忆。
    _enqueue_beat(
        fake_llm,
        intentions={"乙": "乙独自在房间里走动。"},
        narrative="乙独自在房间里走动，没人搭话。",
    )
    anyio.run(engine.advance)
    jia = engine.state().characters["甲"]
    assert len(jia.memories) == 1
    assert "乙独自在房间里走动" not in "".join(m.text for m in jia.memories)
    assert isinstance(engine.inject("甲", "离场者不能注入。"), UnknownCharacter)

    # 回场校验并写回场事件；下一拍甲能行动，但看不到离场期间的对话。
    clock_before_return = state.clock
    assert isinstance(engine.return_character("甲", "room"), Applied)
    jia = engine.state().characters["甲"]
    assert jia.next_free >= clock_before_return
    assert any(
        event.kind == "action" and event.owner_name == "甲" and "回到" in event.result
        for event in engine.events()
    )
    _enqueue_beat(
        fake_llm,
        intentions={"乙": "乙抬头看甲。", "甲": "甲把茶杯放回桌上。"},
        narrative="甲把茶杯放回桌上，乙抬头看他。",
    )
    anyio.run(engine.advance)
    jia_prompts = [
        "\n".join(text for _role, text in messages)
        for schema, messages in fake_llm.calls_with_messages
        if schema is DeliberationOutput and "姓名：甲" in messages[1][1]
    ]
    assert len(jia_prompts) >= 1
    latest = jia_prompts[-1]
    assert "乙独自在房间里走动" not in latest
    assert "离开了房间" in latest or "回到" in latest


def test_all_away_world_fires_future_timer_once_and_stops(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    assert isinstance(engine.depart_character("甲"), Applied)
    assert isinstance(engine.depart_character("乙"), Applied)
    state = engine.state()
    # 无在场角色且无定时器：run 明确结束，不空转、不调模型。
    anyio.run(partial(engine.run, forever=True))
    assert state.step == 0
    assert fake_llm.calls == []

    assert isinstance(engine.schedule_event(10, "厨房计时器响了。", "room"), Applied)
    anyio.run(partial(engine.run, forever=True))
    assert state.step == 1
    assert state.clock == 10
    assert not state.timers
    environment = [e for e in engine.events() if e.kind == "environment"]
    assert len(environment) == 1
    assert environment[0].present_names == []
    assert environment[0].nearby_names == []
    assert fake_llm.calls == [DirectorOutput]  # 无宣言、无叙事、无记忆
    events_len = len(engine.events())
    anyio.run(partial(engine.run, forever=True))
    assert len(engine.events()) == events_len
    assert state.step == 1


def test_return_next_free_never_regresses() -> None:
    state = initial_state(_two_scene_world())
    state.clock = Minutes(20)
    state.characters["甲"].next_free = Minutes(5)
    assert isinstance(state.apply_change(DepartSubject(subject="甲")), Applied)
    assert isinstance(state.apply_change(ReturnSubject(subject="甲", location_id="room")), Applied)
    assert state.characters["甲"].next_free == 20


def test_away_state_roundtrip_and_old_save_defaults(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)
    assert isinstance(engine.depart_character("甲"), Applied)
    # 直接持久化已离场状态，检查往返与旧存档兼容。
    store.persist_state(engine.state())
    resumed = Engine.resume(world_config, fake_llm, store)
    jia = resumed.state().characters["甲"]
    assert jia.presence == "away"
    assert jia.departed_at == 0
    assert jia.last_location_id == "room"
    assert "茶杯" not in {item.name for item in resumed.state().items_at("room")}
    assert isinstance(resumed.return_character("甲", "room"), Applied)
    assert {item.name for item in resumed.state().items_at("room")} >= {"茶杯"}

    path = tmp_path / "run1" / "characters" / "甲.json"
    data = cast("dict[str, object]", json.loads(path.read_text("utf-8")))
    for key in ("presence", "departed_at", "last_location_id", "depart_note"):
        _ = data.pop(key)
    _ = path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    rebuilt = store.load_state().characters["甲"]
    assert rebuilt.presence == "present"
    assert rebuilt.departed_at is None
    assert rebuilt.last_location_id is None
    assert rebuilt.depart_note is None


# ---------------------------------------------------------------------------
# 事件发生时冻结听众


def _audience_event(**updates: object) -> WorldEvent:
    base = WorldEvent(
        start=Minutes(0),
        step=1,
        kind="speech",
        owner_name="乙",
        intention="低语。",
        result="低语。",
        location_id="room",
        influenced_names=[],
        present_names=["乙", "甲"],
        nearby_names=["丙"],
        propagation="loud",
    )
    return base.model_copy(update=updates)


def test_new_mainline_inherits_close_on_subgoals_setting() -> None:
    state = initial_state(_two_scene_world())
    character = state.characters["甲"]
    assert character.goal_tree.main.close_on_subgoals is True
    changes = mint_legislation(
        "甲",
        "mainline",
        DeliberationOutput(thoughts="换目标。", intention="重新开始。", new_mainline="新主线"),
        close_on_subgoals=False,
    )
    assert len(changes) == 1
    change = changes[0]
    assert isinstance(change, SetMainline)
    assert change.main.close_on_subgoals is False


def test_frozen_audience_blocks_later_arrivals_and_empty_means_nobody() -> None:
    event = _audience_event()
    assert event_visible_to(event, "甲", "room")
    assert event_visible_to(event, "甲", "hall")  # 当时在场，后来搬走仍可回看自己见过的
    assert event_visible_to(event, "丙", "hall", viewer_neighbors=frozenset({"room"}))
    assert not event_visible_to(event, "丁", "room")  # 后来搬到同地点也不能回看
    empty = event.model_copy(update={"present_names": [], "nearby_names": []})
    assert not event_visible_to(empty, "甲", "room")
    assert not event_visible_to(empty, "丙", "hall", viewer_neighbors=frozenset({"room"}))
    private = event.model_copy(update={"visibility": "private"})
    assert not event_visible_to(private, "甲", "room")
    involved = private.model_copy(update={"influenced_names": ["甲"]})
    assert event_visible_to(involved, "甲", "hall")
    legacy = event.model_copy(update={"present_names": None, "nearby_names": None})
    assert event_visible_to(legacy, "丁", "room")  # 旧事件缺字段才走地点兼容
    assert not event_visible_to(legacy, "丁", "hall")


def test_scene_history_hides_old_talk_from_newcomer() -> None:
    old = WorldEvent(
        start=Minutes(0),
        step=1,
        kind="narrative",
        owner_name=None,
        intention="乙：说话。",
        result="乙说了旧事。",
        location_id="room",
        influenced_names=["乙"],
        present_names=["乙"],
        nearby_names=[],
    )
    arrival = WorldEvent(
        start=Minutes(5),
        step=2,
        kind="action",
        owner_name="甲",
        intention="甲前往房间",
        result="甲从大厅来到房间。",
        location_id="room",
        influenced_names=["甲"],
        present_names=["乙", "甲"],
        nearby_names=[],
    )
    log = EventLog([old, arrival])
    assert log.scene_history("room", frozenset(), present_names=("乙",)) == [old, arrival]
    newcomer_history = log.scene_history("room", frozenset(), present_names=("乙", "甲"))
    assert newcomer_history == [arrival]  # 新来者看不到入住前的对话


# ---------------------------------------------------------------------------
# 同拍确定性与到达语义


class ScriptedLLM:
    """按提示词内容路由响应的异步假模型，可注入不同完成延迟以扰乱响应顺序。"""

    def __init__(self, delays: dict[tuple[type[BaseModel], str], float]) -> None:
        """保存按（输出类型、提示词标记）选择的延迟表。"""
        self._delays: dict[tuple[type[BaseModel], str], float] = delays
        self.calls: list[type[BaseModel]] = []
        self.calls_with_messages: list[tuple[type[BaseModel], Messages]] = []

    async def complete[T: BaseModel](self, messages: Messages, schema: type[T]) -> T:
        """按提示词内容返回确定性响应，并可延迟完成以改变并发返回顺序。"""
        self.calls.append(schema)
        self.calls_with_messages.append((schema, messages))
        user = messages[1][1]
        delay = 0.0
        for (kind, marker), seconds in self._delays.items():
            if kind is schema and marker in user:
                delay = seconds
                break
        if delay:
            await anyio.sleep(delay)
        return cast("T", self._respond(user, schema))

    @staticmethod
    def _respond(user: str, schema: type[BaseModel]) -> BaseModel:  # noqa: PLR0911
        """根据提示词中的场景与角色标记返回对应响应。"""
        if schema is DirectorOutput:
            return DirectorOutput()
        if schema is DeliberationOutput:
            who = "甲" if "姓名：甲" in user else "乙"
            if "当前打算" in user:
                return _deliberation(f"{who}继续站在原地。")
            return _deliberation(f"{who}走向大厅。")
        if schema is SimulateOutput:
            if "地点id: hall" in user:
                return SimulateOutput(narrative="乙开口说了一句只有大厅里的人听见的话。")
            return SimulateOutput(narrative="甲告辞走出房间，前往大厅。")
        if schema is SceneDecision:
            if "地点id: room" in user:
                return SceneDecision(
                    lines=[],
                    time_passed_minutes=5,
                    changes=[MoveSubject(subject="甲", to_location="hall")],
                )
            return SceneDecision(
                lines=[Speech(speaker="乙", text="乙开口说了一句只有大厅里的人听见的话。")],
                time_passed_minutes=5,
                changes=[],
            )
        msg = f"未预期模型类型：{schema.__name__}"
        raise AssertionError(msg)


def test_same_beat_proposals_are_deterministic_under_reversed_delays() -> None:
    config = _move_world()
    delays_a: dict[tuple[type[BaseModel], str], float] = {
        (SceneDecision, "地点id: hall"): 0.03,
    }
    delays_b: dict[tuple[type[BaseModel], str], float] = {
        (SceneDecision, "地点id: room"): 0.03,
    }
    engine_a = _run_scripted(config, delays_a)
    engine_b = _run_scripted(config, delays_b)
    assert engine_a.state().model_dump(mode="json") == engine_b.state().model_dump(mode="json")
    events_a = [event.model_dump(mode="json") for event in engine_a.events()]
    events_b = [event.model_dump(mode="json") for event in engine_b.events()]
    assert events_a == events_b

    narratives = [event for event in engine_a.events() if event.kind == "narrative"]
    assert [event.location_id for event in narratives] == ["hall", "room"]
    assert narratives[0].present_names == ["乙"]
    assert narratives[1].present_names == ["甲"]
    arrivals = [event for event in engine_a.events() if event.kind == "action"]
    assert len(arrivals) == 1
    assert arrivals[0].location_id == "hall"
    assert arrivals[0].result == "甲从房间来到大厅。"
    assert arrivals[0].present_names == ["乙", "甲"]
    assert engine_a.state().characters["甲"].location_id == "hall"
    assert engine_a.state().clock == 5


def _run_scripted(config: WorldConfig, delays: dict[tuple[type[BaseModel], str], float]) -> Engine:
    """用脚本化假模型运行一拍，返回引擎实例。"""
    llm = ScriptedLLM(delays)
    engine = Engine(config, llm)
    anyio.run(engine.run, 1)
    return engine


def test_arrival_takes_effect_at_beat_end_and_only_arrival_fact_reaches_next_beat() -> None:
    config = _move_world()
    llm = ScriptedLLM({})
    engine = Engine(config, llm)
    anyio.run(engine.run, 2)
    events = list(engine.events())
    arrivals = [e for e in events if e.kind == "action"]
    assert len(arrivals) == 1  # 到达只记录一次，不在下一拍重演出门
    jia_prompts = [
        "\n".join(text for _role, text in messages)
        for schema, messages in llm.calls_with_messages
        if schema is DeliberationOutput and "姓名：甲" in messages[1][1]
    ]
    assert len(jia_prompts) == 2
    second = jia_prompts[1]
    assert "只有大厅里的人听见的话" not in second  # 入场前的话没听见
    assert "甲从房间来到大厅" in second


# ---------------------------------------------------------------------------
# 准入拒绝与重写


def test_rejected_physical_change_triggers_single_rewrite(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    for name in sorted(("甲", "乙")):
        fake_llm.enqueue(_deliberation(f"{name}要行动。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[],
            time_passed_minutes=9,
            changes=[MoveSubject(subject="乙", to_location="nowhere")],
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative="甲推了乙一把，乙仍站在房间里。"))
    fake_llm.enqueue(SceneDecision(lines=[], time_passed_minutes=4, changes=[]))
    anyio.run(engine.run, 1)
    state = engine.state()
    assert state.clock == 4  # 使用重写稿的新耗时
    assert state.characters["乙"].location_id == "room"
    narratives = [e for e in engine.events() if e.kind == "narrative"]
    assert len(narratives) == 1
    assert narratives[0].prose == "甲推了乙一把，乙仍站在房间里。"
    assert fake_llm.calls.count(SimulateOutput) == 1
    assert fake_llm.calls.count(SceneDecision) == 2
    rewrite_prompt = [
        "\n".join(m[1] for m in messages)
        for schema, messages in fake_llm.calls_with_messages
        if schema is SceneDecision
    ][1]
    assert "未知地点：nowhere" in rewrite_prompt
    assert "nowhere" in rewrite_prompt


def test_double_item_handoff_in_same_beat_is_rejected_and_rewritten(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    for name in sorted(("甲", "乙")):
        fake_llm.enqueue(_deliberation(f"{name}要行动。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[],
            time_passed_minutes=3,
            changes=[
                MoveSubject(actor="甲", subject="茶杯", to_location="room", holder="甲"),
                MoveSubject(actor="甲", subject="茶杯", to_location="hall"),
            ],
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative="茶杯一直在甲手里。"))
    fake_llm.enqueue(SceneDecision(lines=[], time_passed_minutes=2, changes=[]))
    anyio.run(engine.run, 1)
    assert fake_llm.calls.count(SimulateOutput) == 1
    rewrite_prompt = [
        "\n".join(m[1] for m in messages)
        for schema, messages in fake_llm.calls_with_messages
        if schema is SceneDecision
    ][1]
    assert "重复处置" in rewrite_prompt
    assert engine.state().items["茶杯"].location_id == "room"
    assert engine.state().items["茶杯"].holder == "甲"


def test_second_rejection_aborts_whole_beat_without_side_effects(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)
    for name in sorted(("甲", "乙")):
        fake_llm.enqueue(_deliberation(f"{name}要行动。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[],
            time_passed_minutes=5,
            changes=[MoveSubject(subject="乙", to_location="nowhere")],
        )
    )
    fake_llm.enqueue(
        SceneDecision(
            lines=[],
            time_passed_minutes=5,
            changes=[MoveSubject(subject="乙", to_location="nowhere")],
        )
    )
    with pytest.raises(EngineAbortedError, match="重写后变更仍未能通过准入校验"):
        anyio.run(engine.run, 1)
    assert engine.state().step == 0
    assert engine.state().clock == 0
    assert engine.state().characters["乙"].location_id == "room"
    assert len(engine.events()) == 0
    saved = store.load_state()
    assert saved.step == 0
    assert saved.characters["乙"].location_id == "room"
    assert len(store.load_events()) == 0
    failure = cast(
        "dict[str, object]",
        json.loads((tmp_path / "run1" / "failure.json").read_text("utf-8")),
    )
    assert failure["stage"] == "裁决者"


# ---------------------------------------------------------------------------
# 测试世界辅助


def _two_scene_world() -> WorldConfig:
    return WorldConfig(
        memory=MemorySettings(cap=20, condense_keep=4),
        name="一致性测试世界",
        start_clock="20:00",
        max_steps=5,
        director=DirectorSettings(every=1, act_above=70),
        dynamics=DynamicsSettings(
            max_characters=None, max_locations=None, max_items=None, item_lifecycle=True
        ),
        worldview=Worldview(statement="测试世界观。"),
        storyteller=StorytellerCard(name="测试讲述者", tendency="平稳推进。"),
        relations={},
        story=StoryPlan(arc="测试剧情。", timers=[], triggers=[], casting={}),
        locations=[
            LocationSpec(
                card=LocationCard(id="room", name="房间", description="一个安静的房间。"),
                neighbors=["hall"],
                exits=["hall"],
            ),
            LocationSpec(
                card=LocationCard(id="hall", name="大厅", description="一个开阔的大厅。"),
                neighbors=["room"],
                exits=["room"],
            ),
        ],
        characters=[
            CharacterSpec(
                card=CharacterCard(name="甲", persona="测试角色甲。"),
                location_id="room",
                goal_tree=GoalTree(
                    main=MainGoal(text="目标甲"),
                    subs=[SubGoal(id="子甲", text="甲的子目标。")],
                ),
                retirable=True,
                goal_invincible=False,
            ),
            CharacterSpec(
                card=CharacterCard(name="乙", persona="测试角色乙。"),
                location_id="hall",
                goal_tree=GoalTree(main=MainGoal(text="目标乙")),
                retirable=True,
                goal_invincible=False,
            ),
        ],
        items=[ItemSpec(name="茶杯", location_id="room", holder="甲", attributes={})],
    )


def _move_world() -> WorldConfig:
    """甲在房间、乙在大厅的可跨场世界。"""
    return _two_scene_world()
