"""引擎主循环集成测试：基于确定性 FakeLLM 验证连续节拍推进全流程。

同一时间边界上同场景的全体就绪角色并行宣言，一次叙事合成调用产出整拍场面。
场景裁决通过准入后落账成文，再执行记忆与导演评估。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import partial
from itertools import count
from typing import TYPE_CHECKING, cast

import anyio
import pytest

from world_engine.config import (
    CharacterSpec,
    DirectorSettings,
    DynamicsSettings,
    MemorySettings,
    WorldConfig,
)
from world_engine.director import (
    apply_director_verdict,
    enforce_exhausted_mains,
    pending_resolutions,
)
from world_engine.engine import Engine
from world_engine.errors import EngineAbortedError
from world_engine.events import (
    EventLog,
    WorldEvent,
    event_visible_to,
    goal_milestone_event,
    render_events,
)
from world_engine.injection import Injected, UnknownCharacter
from world_engine.memory import append_notes
from world_engine.schemas import (
    CharacterCard,
    CondenseOutput,
    DeliberationOutput,
    DepartSubject,
    DirectorOutput,
    GoalProgress,
    GoalStep,
    GoalTree,
    IntentCorrection,
    LocationCard,
    MainGoal,
    MoveSubject,
    SceneChange,
    ScheduleEvent,
    SetAttribute,
    SpawnItem,
    SpeechCheck,
    SubGoal,
    UpdateGoal,
    WaitKind,
    WaitSpec,
    WorldTrigger,
)
from world_engine.simulation.models import (
    SceneDecision,
    SimulateOutput,
    Speech,
)
from world_engine.state import (
    Applied,
    CharacterState,
    Minutes,
    Rejected,
    StandingIntention,
    WaitingState,
    WorldState,
    initial_state,
)
from world_engine.store import RunMeta, RunStore

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel

    from tests.fakes import FakeLLM


# 预置子目标台阶：乙这类初始无子目标的角色默认带两条台阶，省去每条测试手动补齐。
_CANNED_SUBGOALS: tuple[str, ...] = ("先迈出第一步。", "再迈出第二步。")
_DEFAULT_INTENTIONS = count(1)


def _checks(texts: tuple[str, ...]) -> list[GoalStep]:
    """构造带问话验收条件的测试目标。"""
    return [
        GoalStep(
            text=text,
            check=SpeechCheck(speaker="乙", audience="甲", act="ask", topic=text, terms=[text]),
        )
        for text in texts
    ]


def _deliberation(  # noqa: PLR0913 — 预置响应的快捷构造函数，逐项具名最易读
    intention: str | None = None,
    *,
    thoughts: str = "思考。",
    horizon: int = 15,
    subgoals: tuple[str, ...] = _CANNED_SUBGOALS,
    mainline: str | None = None,
    speech: str | None = None,
) -> DeliberationOutput:
    """构造一条预置的角色想法输出，默认附带子目标台阶以满足首次拆解要求。"""
    text = intention if intention is not None else f"做点什么（{next(_DEFAULT_INTENTIONS)}）。"
    return DeliberationOutput(
        thoughts=thoughts,
        intention=text,
        speech=speech,
        horizon_minutes=horizon,
        targets=[],
        new_subgoals=_checks(subgoals),
        new_mainline=mainline,
    )


@dataclass(frozen=True, slots=True)
class BeatOutcome:
    """拍内合成素材：一位行动者的结果片段、时长与携带变更。"""

    result: str
    duration_minutes: int = 5
    changes: tuple[SceneChange, ...] = ()


def _outcome(
    name: str, *, duration: int = 10, changes: list[SceneChange] | None = None
) -> BeatOutcome:
    """为指定角色构造一条预置结果片段（「某人做了事。」）、持续时长与状态变更。"""
    return BeatOutcome(
        result=f"{name}做了事。", duration_minutes=duration, changes=tuple(changes or ())
    )


@dataclass(frozen=True, slots=True)
class BeatScript:
    """单场景一个节拍的预置响应（模拟管线形状）；deliberations 按消费序入队（乙先于甲）。

    叙事/时长/变更缺省从 ``outcomes`` 合成（结果串成正文、最大时长作 time_passed、
    changes 汇总），显式字段优先。
    """

    deliberations: tuple[DeliberationOutput, ...] = ()
    outcomes: tuple[BeatOutcome, ...] = ()
    narrative: str = ""
    time_passed: int | None = None  # 缺省取 outcomes 最大时长，无动作则 5
    changes: tuple[SceneChange, ...] | None = None  # 缺省汇总 outcomes 的 changes
    lines: tuple[Speech, ...] = ()
    condense_count: int = 0
    director: DirectorOutput | None = None  # 缺省也预置一次空评估，避免维护阶段缺产


def _simulate_of(script: BeatScript) -> SimulateOutput:
    """缺省正文串各结果片段；显式 narrative 优先。"""
    body = script.narrative or "".join(outcome.result for outcome in script.outcomes)
    return SimulateOutput(narrative=body or "甲没有回答。")


def _decision_of(script: BeatScript) -> SceneDecision:
    """缺省时长取 outcomes 最大时长、变更汇总 outcomes 的 changes；显式字段优先。"""
    time_passed = script.time_passed
    if time_passed is None:
        time_passed = max((o.duration_minutes for o in script.outcomes), default=5)
    changes = script.changes
    if changes is None:
        changes = tuple(change for outcome in script.outcomes for change in outcome.changes)
    return SceneDecision(
        lines=list(script.lines), time_passed_minutes=time_passed, changes=list(changes)
    )


def _enqueue_beat(fake: FakeLLM, script: BeatScript) -> None:
    """按节拍预置宣言、裁决、叙事和维护结果。"""
    for deliberation in script.deliberations:
        fake.enqueue(deliberation)
    fake.enqueue(_simulate_of(script))
    fake.enqueue(_decision_of(script))
    for _ in range(script.condense_count):
        fake.enqueue(CondenseOutput(summary="早期摘要。"))
    fake.enqueue(script.director if script.director is not None else DirectorOutput())


def _three_world(world_config: WorldConfig) -> WorldConfig:
    """甲乙@room、丙@hall 的变体：跨场景并行编织与感知隔离的基准世界。"""
    jia, yi = world_config.characters
    return world_config.model_copy(
        update={
            "characters": [
                jia,
                yi,
                CharacterSpec(
                    card=CharacterCard(name="丙", persona="测试角色丙。"),
                    location_id="hall",
                    goal_tree=yi.goal_tree,
                    retirable=True,
                    goal_invincible=False,
                ),
            ]
        }
    )


def _prompt_texts(fake: FakeLLM, schema: type[BaseModel]) -> list[str]:
    """把某类调用的每条消息拼成完整提示词文本，供内容断言。"""
    return [
        "\n".join(text for _role, text in msgs)
        for got, msgs in fake.calls_with_messages
        if got is schema
    ]


def _crowd_world(world_config: WorldConfig) -> WorldConfig:
    """甲乙丙同处 room 的变体：同拍三名宣言者共用一次叙事合成的基准世界。"""
    jia, yi = world_config.characters
    return world_config.model_copy(
        update={
            "characters": [
                jia,
                yi,
                CharacterSpec(
                    card=CharacterCard(name="丙", persona="测试角色丙。"),
                    location_id="room",
                    goal_tree=yi.goal_tree,
                    retirable=True,
                    goal_invincible=False,
                ),
            ]
        }
    )


# ---------------------------------------------------------------------------
# 模拟管线节拍：宣言 → 裁决 → 准入 → 正文 → narrative 事件
# ---------------------------------------------------------------------------

_SCENE_NARRATIVE = "乙擦净了桌面，丙把茶具归位，甲翻过一页书。"


def test_simulated_beat_consumes_pipeline_and_lands_narrative_event(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(_crowd_world(world_config), fake_llm)
    for intention in ("丙整理茶具。", "乙先擦桌子。", "甲继续看书。"):  # 码点序：丙、乙、甲
        fake_llm.enqueue(_deliberation(intention))
    fake_llm.enqueue(SimulateOutput(narrative=_SCENE_NARRATIVE))
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=7))
    anyio.run(engine.run, 1)

    assert fake_llm.calls[:5] == [
        DeliberationOutput,
        DeliberationOutput,
        DeliberationOutput,
        SceneDecision,
        SimulateOutput,
    ]
    # narrative 事件：世界口吻、在场宣言作意图、正文作结果、在场者全员收事件。
    events = [e for e in engine.events().recent(99) if e.kind == "narrative"]
    assert len(events) == 1
    event = events[0]
    assert (event.owner_name, event.location_id, event.step, event.start) == (None, "room", 1, 0)
    assert event.intention == "丙：丙整理茶具。；乙：乙先擦桌子。；甲：甲继续看书。"
    assert "乙擦净了桌面" in (event.prose or "")
    assert event.influenced_names == ["丙", "乙", "甲"]  # 码点序在场者
    # 裁决时长统一推进全体宣言者：next_free = clock + time_passed。
    state = engine.state()
    assert state.clock == 7
    for name in ("甲", "乙", "丙"):
        assert state.characters[name].next_free == 7
    assert state.characters["甲"].memories  # narrative 事件是可感知事件，进记忆


def test_simulated_beat_applies_accepted_changes(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("乙的打算。"),
                _deliberation("甲的打算。"),
            ),  # 乙先
            changes=(
                SetAttribute(actor="甲", subject="茶杯", attribute="内容物", value="空"),
                MoveSubject(subject="乙", to_location="hall"),
            ),
        ),
    )
    anyio.run(engine.run, 1)

    state = engine.state()
    assert state.items["茶杯"].attributes["内容物"] == "空"
    assert state.characters["乙"].location_id == "hall"
    # 叙事事件记发生地：乙虽被裁决移走，事件仍落 room，原地者可感知。
    event = next(e for e in engine.events().recent(99) if e.kind == "narrative")
    assert event.location_id == "room"
    # 场景行动不会自动完成目标。乙的立项仍会产生里程碑。
    milestones = [e for e in engine.events().recent(99) if e.kind == "goal"]
    assert [(m.owner_name, m.goal_node) for m in milestones] == [
        ("乙", "台阶1"),
        ("乙", "台阶2"),
    ]
    assert state.characters["甲"].goal_tree.subs[0].status == "active"


def test_simulation_failure_aborts_run(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    engine = Engine(world_config, fake_llm)
    # 只预置想法：叙事桶空 → 管线失败，整局立即终止，不再推进任何节拍。
    fake_llm.enqueue(_deliberation())  # 乙
    fake_llm.enqueue(_deliberation())  # 甲
    with pytest.raises(EngineAbortedError, match="裁决者"):
        anyio.run(engine.run, 1)

    assert engine.state().step == 0
    assert len(engine.events()) == 0
    assert fake_llm.calls.count(SceneDecision) == 1


def test_zero_time_passed_still_advances_one_minute(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            time_passed=0,  # 裁决报零时长：仍须按最小步进前进，防同一边界重演
        ),
    )
    anyio.run(engine.run, 1)

    for name in ("甲", "乙"):
        assert engine.state().characters[name].next_free >= 1
    assert engine.state().clock >= 1


def test_narrative_event_replays_outcome(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(deliberations=(_deliberation(), _deliberation())),
    )
    anyio.run(engine.run, 1)

    event = next(e for e in engine.events().recent(99) if e.kind == "narrative")
    rendered = render_events([event], {"room": "房间"}, clip=80)
    assert "做点什么" not in rendered
    assert event.result in rendered
    # 感知缺省公开：同地点者可见，他处者不可见。
    assert event_visible_to(event, "甲")
    assert not event_visible_to(event, "丙")


# ---------------------------------------------------------------------------
# 节拍契约：同边界共拍、存续携带、耦合收口、区间事件
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 场景并行、结算与感知
# ---------------------------------------------------------------------------


def test_beats_advance_clock_and_record_events(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=10)),
        ),
    )
    # 第二拍边界 10：narrative 事件点名全员重想；时长改由裁决统一给出。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(engine.run, 2)

    state = engine.state()
    assert state.step == 2
    assert state.clock == 15  # 拍1 覆盖 10 分钟（裁决取最大时长）+ 拍2 覆盖 5 分钟
    narratives = [e for e in engine.events().recent(99) if e.kind == "narrative"]
    assert [e.step for e in narratives] == [1, 2]
    assert [e.start for e in narratives] == [0, 10]
    assert state.characters["甲"].memories
    assert state.characters["乙"].memories


def test_scene_simulation_is_scoped_to_one_location(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    three = _three_world(world_config)
    engine = Engine(three, fake_llm)
    # 想法消费序：hall 场景先发起（丙），room 场景按名字序（乙、甲）；随后每场景
    # 一次叙事合成（hall 先于 room），裁决先于叙事。
    fake_llm.enqueue(_deliberation("丙去大厅巡视。"))  # 丙
    fake_llm.enqueue(_deliberation("乙在房间做事。"))  # 乙
    fake_llm.enqueue(_deliberation("甲在房间看书。"))  # 甲
    fake_llm.enqueue(SimulateOutput(narrative="丙在大厅里巡视了一圈，脚步声在高顶下回荡。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="丙", text="丙在大厅里巡视了一圈，脚步声在高顶下回荡。")],
            changes=[],
            time_passed_minutes=5,
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative="乙在房间做事，甲在旁边看书，两人没有说话。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="乙", text="乙在房间做事，甲在旁边看书，两人没有说话。")],
            changes=[],
            time_passed_minutes=5,
        )
    )
    anyio.run(engine.run, 1)

    assert fake_llm.calls.count(SimulateOutput) == 2
    simulations = _prompt_texts(fake_llm, SceneDecision)
    hall_text, room_text = simulations
    assert "丙：丙去大厅巡视。" in hall_text
    assert "乙：乙在房间做事。" not in hall_text  # 场景隔离：大厅叙事看不到房间宣言
    assert "乙：乙在房间做事。" in room_text
    assert "甲：甲在房间看书。" in room_text
    assert "丙：丙去大厅巡视。" not in room_text
    assert "测试角色丙。" not in room_text  # 房间叙事的公开信息只含本场景角色
    events = [e for e in engine.events().recent(99) if e.kind == "narrative"]
    assert [e.location_id for e in events] == ["hall", "room"]  # hall 整拍先落账
    assert engine.state().characters["丙"].next_free == 5


def test_scene_simulation_failure_aborts_whole_run(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    three = _three_world(world_config)
    engine = Engine(three, fake_llm)
    for intention in ("丙去大厅巡视。", "乙在房间做事。", "甲在房间看书。"):
        fake_llm.enqueue(_deliberation(intention))
    # hall 场景先叙事（地点 id 序）：只预置它的管线响应；room 场景叙事桶空 → 失败即终止整局。
    fake_llm.enqueue(SimulateOutput(narrative="丙在大厅里巡视了一圈，脚步声在高顶下回荡。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="丙", text="丙在大厅里巡视了一圈，脚步声在高顶下回荡。")],
            changes=[],
            time_passed_minutes=5,
        )
    )

    with pytest.raises(EngineAbortedError, match="裁决者"):
        anyio.run(engine.run, 1)

    assert engine.state().step == 0  # 未完成的整拍不落定
    assert fake_llm.calls.count(SceneDecision) == 2


def test_memory_prompts_exclude_other_location_events(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    three = _three_world(world_config)
    engine = Engine(three, fake_llm)
    fake_llm.enqueue(_deliberation("丙去大厅巡视。"))
    fake_llm.enqueue(_deliberation("乙在房间做事。"))
    fake_llm.enqueue(_deliberation("甲在房间看书。"))
    fake_llm.enqueue(SimulateOutput(narrative="丙在大厅里巡视了一圈，脚步声在高顶下回荡。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="丙", text="丙在大厅里巡视了一圈，脚步声在高顶下回荡。")],
            changes=[],
            time_passed_minutes=5,
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative="乙在房间做事，甲在旁边看书，两人没有说话。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="乙", text="乙在房间做事，甲在旁边看书，两人没有说话。")],
            changes=[],
            time_passed_minutes=5,
        )
    )
    anyio.run(engine.run, 1)

    # 记忆按感知者分区，只引用本场景的实际结果。
    sections = {
        n: "\n".join(m.text for m in c.memories) for n, c in engine.state().characters.items()
    }
    assert set(sections) == {"甲", "乙", "丙"}
    assert "丙在大厅里巡视了一圈" in sections["丙"]
    assert "乙在房间做事，甲在旁边看书" not in sections["丙"]  # 丙的区块不含 room 事件
    assert "乙在房间做事，甲在旁边看书" in sections["甲"]
    assert "丙在大厅里巡视了一圈" not in sections["甲"]  # 甲的区块不含 hall 事件
    assert engine.state().characters["丙"].memories  # 丙只从自己的可感知事件生成记忆


# ---------------------------------------------------------------------------
# 感知路由：邻接 loud 动静跨场可闻，normal/private 不外传
# ---------------------------------------------------------------------------


def _adjacent_world(world_config: WorldConfig) -> WorldConfig:
    """甲乙所在的 room 声明可闻 hall：邻接路由的基准世界。"""
    return world_config.model_copy(
        update={
            "locations": [
                world_config.locations[0].model_copy(update={"neighbors": ["hall"]}),
                world_config.locations[1],
            ]
        }
    )


def _hall_boom(
    step: int, *, present: list[str] | None = None, nearby: list[str] | None = None
) -> WorldEvent:
    """构造一条发生在大厅的 loud 环境事件，供邻接感知测试使用。"""
    return WorldEvent(
        start=Minutes(step * 10),
        end=None,
        step=step,
        kind="environment",
        owner_name=None,
        intention="一声巨响",
        result="玻璃碎了一地。",
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id="hall",
        influenced_names=[],
        visibility="public",
        propagation="loud",
        goal_node=None,
        present_names=present or [],
        nearby_names=nearby or [],
    )


def test_adjacent_loud_event_reaches_deliberation(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(_adjacent_world(world_config), fake_llm)
    engine.events().append(_hall_boom(0, nearby=["甲", "乙"]))
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙的打算。"), _deliberation("甲的打算。")),
        ),
    )
    anyio.run(engine.run, 1)

    # perceive 传邻接：房间两人的想法上下文都听得见大厅巨响。
    for text in _prompt_texts(fake_llm, DeliberationOutput):
        assert "（隔处传来）" in text
        assert "玻璃碎了一地。" in text


def test_loud_without_adjacency_never_crosses_scenes(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    three = _three_world(world_config)  # 无邻接声明
    engine = Engine(three, fake_llm)
    engine.events().append(_hall_boom(0, present=["丙"]))
    fake_llm.enqueue(_deliberation("丙去大厅巡视。"))
    fake_llm.enqueue(_deliberation("乙在房间做事。"))
    fake_llm.enqueue(_deliberation("甲在房间看书。"))
    fake_llm.enqueue(SimulateOutput(narrative="丙在大厅里巡视了一圈，脚步声在高顶下回荡。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="丙", text="丙在大厅里巡视了一圈，脚步声在高顶下回荡。")],
            changes=[],
            time_passed_minutes=5,
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative="乙在房间做事，甲在旁边看书，两人没有说话。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="乙", text="乙在房间做事，甲在旁边看书，两人没有说话。")],
            changes=[],
            time_passed_minutes=5,
        )
    )
    anyio.run(engine.run, 1)

    # loud 只是必要条件：没有邻接声明，巨响对房间人仍不可见。
    for text in _prompt_texts(fake_llm, DeliberationOutput)[1:]:  # 乙、甲的房间想法
        assert "玻璃碎了一地。" not in text
    sections = {
        n: "\n".join(m.text for m in c.memories) for n, c in engine.state().characters.items()
    }
    assert "玻璃碎了一地。" not in sections["甲"]


def test_memories_anchor_at_beat_time_not_advanced_clock(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=10), _outcome("甲", duration=600)),
            time_passed=10,  # 裁决只报 10 分钟：拍尾时钟不越过叙事覆盖的时长
        ),
    )
    anyio.run(engine.run, 1)

    assert engine.state().clock == 10
    for name in ("甲", "乙"):
        assert all(m.t == 0 for m in engine.state().characters[name].memories)


def test_accepted_move_keeps_event_at_origin_scene(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """裁决的移动仍只把叙事落在原场景；场景描述由裁决经准入门改写。"""
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙的打算。"), _deliberation("甲的打算。")),
            changes=(
                MoveSubject(subject="乙", to_location="hall"),
                SetAttribute(
                    actor="甲", subject="room", attribute="description", value="桌面擦净了。"
                ),
            ),
        ),
    )
    anyio.run(engine.run, 1)

    # 叙事事件记发生地：乙虽被裁决移走，事件仍落 room，拍首在场者全收。
    event = next(e for e in engine.events().recent(99) if e.kind == "narrative")
    assert event.location_id == "room"
    assert "乙" in event.influenced_names
    assert engine.state().characters["乙"].location_id == "hall"  # 状态是移动后
    # 场景描述改写走唯一准入门：只有被裁决点名的地点变，别的保持原描述。
    assert engine.state().locations["room"].description == "桌面擦净了。"
    assert engine.state().locations["hall"].description == "一个开阔的大厅。"


def test_long_time_passed_characters_drop_out_of_the_loop(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    assert isinstance(
        engine.add_character(
            CharacterCard(name="丙", persona="测试角色丙。"), location="hall", mainline="目标丙"
        ),
        Applied,
    )
    # 第一拍两场景并行：hall 短拍（10 分钟），room 长拍（裁决报 600，钳制到 120）。
    fake_llm.enqueue(_deliberation("丙巡视大厅。"))  # hall 先
    fake_llm.enqueue(_deliberation("乙在房间做事。"))
    fake_llm.enqueue(_deliberation("甲在房间看书。"))
    fake_llm.enqueue(SimulateOutput(narrative="丙在大厅里巡视了一圈，脚步声在高顶下回荡。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="丙", text="丙在大厅里巡视了一圈，脚步声在高顶下回荡。")],
            changes=[],
            time_passed_minutes=10,
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative="乙在房间做事，甲在旁边看书，两人没有说话。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[Speech(speaker="乙", text="乙在房间做事，甲在旁边看书，两人没有说话。")],
            changes=[],
            time_passed_minutes=600,
        )
    )
    # 第二拍边界 10：只有丙就绪（甲乙 next_free=120 退出循环），hall 独享整拍。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("丙继续巡视。"),),
            time_passed=10,
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(engine.run, 2)

    step_two = [e for e in engine.events().recent(99) if e.step == 2]
    assert {e.location_id for e in step_two} == {"hall"}  # 房间整拍缺席
    assert engine.state().clock == 20  # 时钟只随丙推进（10 + 10）
    assert engine.state().characters["甲"].next_free == 120  # 裁决报 600 被钳到上限
    assert engine.state().characters["乙"].next_free == 120
    assert fake_llm.calls.count(DeliberationOutput) == 4  # 第二拍只有丙重想


# ---------------------------------------------------------------------------
# 目标树结算与导演
# ---------------------------------------------------------------------------


def test_director_cannot_complete_main_with_unrelated_quote(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    every_beat = world_config.model_copy(
        update={"director": DirectorSettings(every=1, act_above=70)}
    )
    engine = Engine(every_beat, fake_llm)
    # 第二拍导演试图引用一句无关台词完成主线。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(
                _outcome(
                    "乙",
                    duration=5,
                ),
                _outcome("甲", duration=5),
            ),
            director=DirectorOutput(progress=[], tension=40),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),  # 叙事点名全员重想
            outcomes=(
                _outcome("乙", duration=5),
                _outcome(
                    "甲",
                    duration=5,
                ),
            ),
            lines=(Speech(speaker="甲", text="我喝茶。", act="commit", topic="问卷"),),
            director=DirectorOutput(
                progress=[
                    GoalProgress(
                        name="甲", node="main", note="达成", evidence="我喝茶。", status="completed"
                    )
                ],
                tension=40,
            ),
        ),
    )
    anyio.run(engine.run, 2)

    jia = engine.state().characters["甲"].goal_tree
    assert not jia.main.note
    assert jia.main.status == "active"
    assert [sub.id for sub in jia.subs] == ["子甲"]
    yi = engine.state().characters["乙"]
    assert yi.goal_tree.main.text == "目标乙"
    assert not yi.goal_history


def test_subgoal_settlement_unblocks_next_subgoal(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    tree = GoalTree(
        main=MainGoal(text="目标甲"),
        subs=[
            SubGoal(
                id="子甲",
                text="甲的子目标。",
                check=SpeechCheck(
                    speaker="甲", audience="乙", act="commit", topic="问卷", terms=["同意"]
                ),
            ),
            SubGoal(
                id="后手",
                text="后续步骤。",
                check=SpeechCheck(
                    speaker="甲", audience="乙", act="commit", topic="问卷", terms=["同意"]
                ),
                requires=["子甲"],
            ),
        ],
    )
    chained = world_config.model_copy(
        update={
            "characters": [
                CharacterSpec(
                    card=CharacterCard(name="甲", persona="测试角色甲。"),
                    location_id="room",
                    goal_tree=tree,
                    retirable=True,
                    goal_invincible=False,
                ),
                world_config.characters[1],
            ]
        }
    )
    engine = Engine(chained, fake_llm)
    # 首拍甲了结「子甲」；narrative 事件点名全员重想，此后每拍甲的想法提示词
    # 都应显示「后手」解冻。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            lines=(Speech(speaker="甲", text="我同意。", act="commit", topic="问卷"),),
            director=DirectorOutput(
                progress=[
                    GoalProgress(name="甲", node="子甲", status="completed", evidence="我同意。")
                ]
            ),
            deliberations=(_deliberation(horizon=15), _deliberation(horizon=10)),  # 乙、甲
            outcomes=(
                _outcome("乙", duration=5),
                _outcome(
                    "甲",
                    duration=5,
                ),
            ),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("甲推进后续步骤。", horizon=15),
                _deliberation("甲接着推进后续步骤。"),
            ),  # 乙、甲（意图与首拍不同，避开复读纠偏）
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(engine.run, 2)

    jia_tree = engine.state().characters["甲"].goal_tree
    assert jia_tree.subs[0].status == "completed"
    assert [sub.id for sub in jia_tree.ready()] == ["后手"]
    jia_prompts = [
        text for text in _prompt_texts(fake_llm, DeliberationOutput) if "姓名：甲" in text
    ]
    assert len(jia_prompts) == 2
    assert "待「子甲」" in jia_prompts[0]  # 了结前：后手被阻塞
    assert "后手：后续步骤。（可推进）" in jia_prompts[1]  # 了结后：下一子目标就绪


def test_director_cannot_repeat_automatic_milestones(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    every_beat = world_config.model_copy(
        update={"director": DirectorSettings(every=1, act_above=70)}
    )
    engine = Engine(every_beat, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(
                _outcome(
                    "乙",
                    duration=10,
                ),
                _outcome("甲", duration=10),
            ),
            director=DirectorOutput(progress=[], tension=20),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),  # 叙事点名全员重想
            outcomes=(
                _outcome("乙", duration=10),
                _outcome(
                    "甲",
                    duration=10,
                ),
            ),
            lines=(Speech(speaker="甲", text="我同意。", act="commit", topic="问卷"),),
            director=DirectorOutput(
                progress=[
                    GoalProgress(name="甲", node="子甲", status="completed", evidence="我同意。")
                ]
            ),
        ),
    )
    anyio.run(engine.run, 2)

    milestones = [e for e in engine.events().recent(99) if e.kind == "goal"]
    assert [(e.owner_name, e.goal_node) for e in milestones] == [
        ("乙", "台阶1"),
        ("乙", "台阶2"),
        ("甲", "子甲"),
        ("甲", "main"),
    ]
    assert all(e.visibility == "private" for e in milestones)
    assert "子目标「子甲」已达成" in milestones[2].result
    assert "主线「目标甲」已达成" in milestones[3].result


def test_auto_close_mints_mainline_milestone(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    closed_tree = GoalTree(
        main=MainGoal(text="目标甲", close_on_subgoals=True),
        subs=[
            SubGoal(
                id="子甲",
                text="甲的子目标。",
                check=SpeechCheck(
                    speaker="甲", audience="乙", act="commit", topic="问卷", terms=["同意"]
                ),
            )
        ],
    )
    closed = world_config.model_copy(
        update={
            "characters": [
                CharacterSpec(
                    card=CharacterCard(name="甲", persona="测试角色甲。"),
                    location_id="room",
                    goal_tree=closed_tree,
                    retirable=True,
                    goal_invincible=False,
                ),
                world_config.characters[1],
            ]
        }
    )
    engine = Engine(closed, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            lines=(Speech(speaker="甲", text="我同意。", act="commit", topic="问卷"),),
            director=DirectorOutput(
                progress=[
                    GoalProgress(name="甲", node="子甲", status="completed", evidence="我同意。")
                ]
            ),
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(
                _outcome("乙", duration=5),
                _outcome(
                    "甲",
                    duration=5,
                ),
            ),
        ),
    )
    anyio.run(engine.run, 1)

    # 甲的里程碑只看甲：乙的立法台阶不混入（另有专项测试覆盖）。
    milestones = [
        e for e in engine.events().recent(99) if e.kind == "goal" and e.owner_name == "甲"
    ]
    assert [e.goal_node for e in milestones] == ["子甲", "main"]
    assert "子目标「子甲」已达成" in milestones[0].result
    assert "主线「目标甲」已达成" in milestones[1].result
    assert "自动收口" in milestones[1].result
    assert engine.state().characters["甲"].goal_tree.main.status == "completed"


def test_stalled_nodes_reach_director_pending_section(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    every_beat = world_config.model_copy(
        update={"director": DirectorSettings(every=1, act_above=70)}
    )
    engine = Engine(every_beat, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=1), _outcome("甲", duration=1)),
            director=DirectorOutput(tension=10),
        ),
    )
    for _ in range(4):  # narrative 事件点名全员重想：每拍两次想法调用
        _enqueue_beat(
            fake_llm,
            BeatScript(
                deliberations=(_deliberation(), _deliberation()),
                outcomes=(_outcome("乙", duration=1), _outcome("甲", duration=1)),
                director=DirectorOutput(tension=10),
            ),
        )
    anyio.run(engine.run, 5)

    director_texts = _prompt_texts(fake_llm, DirectorOutput)
    assert len(director_texts) == 5
    assert "### 待收口（本轮必答）\n（无）" in director_texts[0]  # 久悬阈值未到：首轮清单为空
    fifth = director_texts[4]
    assert "甲｜main｜久悬" in fifth
    assert "甲｜子甲｜久悬" in fifth
    assert "乙｜main｜久悬" in fifth


def test_exhausted_mainline_reaches_pending_section(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    # 收口开关关掉，保持「子目标已了结而主线悬置」的路径耗竭局面。
    jia = world_config.characters[0]
    unclosed = jia.goal_tree.model_copy(
        update={"main": jia.goal_tree.main.model_copy(update={"close_on_subgoals": False})}
    )
    every_beat = world_config.model_copy(
        update={
            "director": DirectorSettings(every=1, act_above=70),
            "characters": [
                CharacterSpec(
                    card=jia.card,
                    location_id=jia.location_id,
                    goal_tree=unclosed,
                    retirable=True,
                    goal_invincible=False,
                ),
                world_config.characters[1],
            ],
        }
    )
    engine = Engine(every_beat, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            lines=(Speech(speaker="甲", text="我同意。", act="commit", topic="问卷"),),
            director=DirectorOutput(
                progress=[
                    GoalProgress(name="甲", node="子甲", status="completed", evidence="我同意。")
                ]
            ),
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(
                _outcome("乙", duration=5),
                _outcome(
                    "甲",
                    duration=5,
                ),
            ),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),  # 叙事点名全员重想
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(engine.run, 2)

    director_texts = _prompt_texts(fake_llm, DirectorOutput)
    assert "甲｜main｜路径耗尽" in director_texts[1]
    assert "甲｜main｜久悬" not in director_texts[1]  # 路径耗尽优先于久悬上报


def test_pending_resolutions_follow_goal_event_history(
    world_config: WorldConfig,
) -> None:
    state = initial_state(world_config)
    events = EventLog()
    assert pending_resolutions(state, events, every=2) == []  # step 0 未到阈值

    state.step = 10  # 五个评估周期无里程碑
    found = {(p.name, p.node, p.reason) for p in pending_resolutions(state, events, every=2)}
    assert found == {
        ("甲", "main", "stalled"),
        ("甲", "子甲", "stalled"),
        ("乙", "main", "stalled"),
    }

    events.append(
        goal_milestone_event(
            Minutes(0), 9, state.characters["甲"], node="main", summary="主线「目标甲」已达成"
        )
    )
    found = {(p.name, p.node, p.reason) for p in pending_resolutions(state, events, every=2)}
    assert ("甲", "main", "stalled") not in found  # 里程碑刷新该节点的计时


def test_pending_resolutions_skip_protected_characters(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    state.characters["甲"].goal_invincible = True
    state.step = 30

    found = {(p.name, p.node, p.reason) for p in pending_resolutions(state, EventLog(), every=2)}

    assert all(name != "甲" for name, _, _ in found)
    assert ("乙", "main", "stalled") in found


def test_enforce_exhausted_mains_skips_protected_characters(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    _ = state.apply_change(UpdateGoal(subject="甲", node="子甲", status="failed"))
    state.characters["甲"].goal_invincible = True
    state.step = 6

    milestones = enforce_exhausted_mains(state, EventLog(), every=2, t=state.clock)

    assert milestones == []
    assert state.characters["甲"].goal_tree.main.status == "active"


def test_pending_resolutions_skip_terminal_mainlines(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    _ = state.apply_change(UpdateGoal(subject="甲", node="main", status="completed"))
    _ = state.apply_change(UpdateGoal(subject="甲", node="子甲", status="failed"))
    state.step = 30

    found = {(p.name, p.node, p.reason) for p in pending_resolutions(state, EventLog(), every=2)}

    # 已了结的主线既不报路径耗尽也不报久悬；重立主线归角色想法与 set_mainline。
    assert all(not (name == "甲" and node == "main") for name, node, _ in found)


def test_exhausted_main_suspended_after_grace_rounds(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    events = EventLog()
    _ = state.apply_change(UpdateGoal(subject="甲", node="子甲", status="failed"))
    events.append(
        goal_milestone_event(
            Minutes(0), 3, state.characters["甲"], node="子甲", summary="子目标「子甲」已失败"
        )
    )

    state.step = 5  # 距最后里程碑不足两个评估周期：仍留给导演必答
    assert enforce_exhausted_mains(state, events, every=2, t=state.clock) == []

    state.step = 6  # 连续两个评估周期未决：系统挂起并铸里程碑
    milestones = enforce_exhausted_mains(state, events, every=2, t=state.clock)
    assert [m.goal_node for m in milestones] == ["main"]
    assert state.characters["甲"].goal_tree.main.status == "suspended"
    assert "已搁置" in milestones[0].result

    assert enforce_exhausted_mains(state, events, every=2, t=state.clock) == []  # 已挂起不再重判


# ---------------------------------------------------------------------------
# 政策与动态编制
# ---------------------------------------------------------------------------


def test_engine_dynamic_roster_api(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    engine = Engine(world_config, fake_llm)
    assert isinstance(
        engine.add_character(
            CharacterCard(name="丙", persona="测试角色丙。"), location="hall", mainline="目标丙"
        ),
        Applied,
    )
    assert isinstance(
        engine.state().apply_change(
            UpdateGoal(subject="甲", node="main", status="suspended", note="收线。")
        ),
        Applied,
    )
    assert isinstance(engine.retire_character("甲"), Applied)
    assert engine.state().items["茶杯"].holder is None  # 甲退场，茶杯掉落
    milestone = next(e for e in engine.events().recent(99) if e.kind == "goal")
    assert "甲 退场" in milestone.intention
    assert "已搁置" in milestone.intention
    assert "乙" in milestone.influenced_names  # 同场同僚目送退场
    assert isinstance(
        engine.add_location(LocationCard(id="yard", name="院子", description="露天。")), Applied
    )
    assert isinstance(engine.remove_item("茶杯"), Applied)
    assert "茶杯" not in engine.state().items
    assert isinstance(engine.retire_character("甲"), Rejected)


def test_retirement_drops_queued_player_intention(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """角色退场即作废其待注入意图；退役名永久保留，续场角色另起名。"""
    engine = Engine(world_config, fake_llm)
    assert isinstance(engine.inject("甲", "玩家注入的旧意图。"), Injected)
    assert isinstance(
        engine.state().apply_change(
            UpdateGoal(subject="甲", node="main", status="suspended", note="收线。")
        ),
        Applied,
    )
    assert isinstance(engine.retire_character("甲"), Applied)
    assert isinstance(
        engine.add_character(
            CharacterCard(name="新甲", persona="测试角色新甲。"),
            location="room",
            mainline="目标新甲",
        ),
        Applied,
    )

    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙做事。"), _deliberation("新甲自动生成。")),
            outcomes=(_outcome("乙", duration=5), _outcome("新甲", duration=5)),
        ),
    )
    anyio.run(engine.run, 1)

    # 旧注入意图随退场作废：新甲本拍走想法生成，宣言不是旧意图。
    event = next(e for e in engine.events().recent(99) if e.kind == "narrative")
    assert "玩家注入的旧意图。" not in event.intention
    assert "新甲：新甲自动生成。" in event.intention


def test_world_trigger_at_retired_location_is_skipped_with_warning(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    assert isinstance(engine.retire_location("hall"), Applied)
    # 退役时瞄准触发器已被丢弃；此处的悬空触发器模拟手改存档，fire 侧兜底跳过。
    engine.state().world_triggers = [WorldTrigger(id="t1", text="大厅钟声。", location_id="hall")]
    caplog.set_level(logging.WARNING, logger="world_engine")
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙做事。"), _deliberation("甲做事。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.run, 1)

    assert not engine.state().world_triggers  # 命中即出队，不发幽灵事件
    assert not [e for e in engine.events().recent(99) if "大厅钟声" in e.result]
    assert any("世界触发器地点已不存在" in record.message for record in caplog.records)


def _suspended_standby(engine: Engine, name: str) -> None:
    """挂起主线＋挂上存续打算：本拍不重想、无立法必答。"""
    assert isinstance(
        engine.state().apply_change(
            UpdateGoal(subject=name, node="main", status="suspended", note="路径走死。")
        ),
        Applied,
    )
    clock = engine.state().clock
    engine.state().characters[name].standing = StandingIntention(
        text=f"{name}继续手头的事。",
        targets=[],
        born=clock,
        horizon=Minutes(clock + 30),
        from_player=False,
    )


def test_pinned_character_survives_retirement(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    """剧本钉住的角色：玩家动词与引擎 API 同门被拒，主线终局也不例外。"""
    dynamic = world_config.model_copy(update={"director": DirectorSettings(every=1, act_above=70)})
    engine = Engine(dynamic, fake_llm)
    engine.state().characters["甲"].retirable = False  # 剧本钉住
    _suspended_standby(engine, "甲")  # 主线已终局：唯一拦着退场的就是钉住
    assert isinstance(engine.retire_character("甲"), Rejected)  # 玩家动词同门被拒
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙做事。"),),  # 甲带存续打算，本拍不重想
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(engine.run, 1)

    assert "甲" in engine.state().characters
    assert isinstance(
        engine.add_character(
            CharacterCard(name="丙", persona="测试角色丙。"), location="hall", mainline="目标丙"
        ),
        Applied,
    )
    assert engine.state().characters["丙"].retirable is True  # 动态入场过客可退


def test_full_scripted_roster_is_normal(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    capped = world_config.model_copy(
        update={
            "dynamics": DynamicsSettings(
                max_characters=2, max_locations=None, max_items=None, item_lifecycle=True
            )
        }
    )
    engine = Engine(capped, fake_llm)
    caplog.set_level(logging.WARNING, logger="world_engine")
    for round_no in range(2):
        _enqueue_beat(
            fake_llm,
            BeatScript(
                deliberations=(
                    _deliberation(f"乙做第{round_no}件事。"),
                    _deliberation(f"甲做第{round_no}件事。"),
                ),
                outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            ),
        )
    anyio.run(engine.run, 2)

    assert len(engine.state().characters) == 2
    assert not any("上限堵塞第 1 轮" in record.message for record in caplog.records)


def test_player_intention_skips_deliberation(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    engine = Engine(world_config, fake_llm)
    assert isinstance(engine.inject("甲", "玩家注入的意图。"), Injected)
    assert isinstance(engine.inject("路人", "随便。"), UnknownCharacter)
    # 注入者本拍不消耗生成调用：只有乙走自动生成，两人同拍进同一次编织。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(),),  # 乙
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.run, 1)

    assert fake_llm.calls.count(DeliberationOutput) == 1
    events = [e for e in engine.events().recent(99) if e.kind == "narrative"]
    assert len(events) == 1
    simulations = _prompt_texts(fake_llm, SceneDecision)
    assert "甲：玩家注入的意图。" in simulations[0]  # 注入意图直达叙事合成的宣言区


# ---------------------------------------------------------------------------
# 出戏纠偏与记忆维护
# ---------------------------------------------------------------------------


def test_meta_thought_gets_one_retry(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    fake_llm.enqueue(  # 乙出戏
        _deliberation("拒演。", thoughts="作为AI语言模型，我拒绝扮演这个目标。")
    )
    fake_llm.enqueue(_deliberation())  # 乙纠偏成功
    fake_llm.enqueue(_deliberation())  # 甲正常
    _enqueue_beat(
        fake_llm,
        BeatScript(outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5))),
    )
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.run, 1)

    # 乙出戏 1 次 + 乙纠偏 1 次 + 甲正常 1 次。
    assert fake_llm.calls.count(DeliberationOutput) == 3
    assert any(
        "[引擎] 角色想法出戏，纠偏重试一次 name=乙" in r.message for r in caplog.records
    )  # 出戏检出是机械闸，日志归 [引擎]；重试调用本身归 [思考者]
    retry_messages = fake_llm.calls_with_messages[1][1]  # 第 2 次调用 = 乙的纠偏重试
    assert any("我拒绝扮演这个目标。" in text for _role, text in retry_messages)
    assert engine.state().step == 1


def test_meta_thought_retry_still_meta_proceeds(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    fake_llm.enqueue(_deliberation("拒演。", thoughts="这一条线，我不接。"))  # 乙出戏
    fake_llm.enqueue(  # 乙仍出戏
        _deliberation("还是不接。", thoughts="作为AI，这一条线，我还是不接。")
    )
    fake_llm.enqueue(_deliberation())  # 甲正常
    _enqueue_beat(
        fake_llm,
        BeatScript(outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5))),
    )
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.run, 1)

    assert "[思考者] 角色想法重试仍出戏，按现有内容继续 name=乙" in [
        r.message for r in caplog.records
    ]
    assert engine.state().step == 1  # 内容性拒演不硬失败，角色照常进入节拍


def test_in_world_screenplay_terms_do_not_trigger_retry(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    # 「剧本」是编剧型角色的戏内合法台词：不得误报出戏、不得消耗纠偏重试。
    fake_llm.enqueue(  # 乙
        _deliberation(thoughts="我要把这段剧本改写成她当主角。")
    )
    fake_llm.enqueue(_deliberation())  # 甲
    _enqueue_beat(
        fake_llm,
        BeatScript(outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5))),
    )
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.run, 1)

    assert fake_llm.calls.count(DeliberationOutput) == 2  # 无纠偏重试
    assert not any("出戏" in record.message for record in caplog.records)


# ---------------------------------------------------------------------------
# 台词意图：宣言携带想说的那句话，直通叙事合成
# ---------------------------------------------------------------------------


def test_speech_intent_reaches_decision_prompt(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    """台词意图全链接通：DeliberationOutput.speech → 宣言 → 意图束 → 叙事提示词。"""
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("乙先擦桌子。"),
                _deliberation("甲开口求证。", speech="昨晚的信是你拿的吗？"),
            ),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.run, 1)

    simulate_text = _prompt_texts(fake_llm, SceneDecision)[0]
    assert "- 甲：甲开口求证。（想说的台词：「昨晚的信是你拿的吗？」）" in simulate_text
    assert "- 乙：乙先擦桌子。" in simulate_text


# ---------------------------------------------------------------------------
# 意图复读：新意图与存续打算逐字相同的定向纠偏
# ---------------------------------------------------------------------------


def test_repeated_intention_gets_refused_retry(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙先擦桌子。"), _deliberation("甲查台账。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("乙换一块抹布。"),
                _deliberation("甲查台账。"),  # 甲：与存续打算逐字相同 → 复读
                _deliberation("甲核对页码。"),  # 甲纠偏重想：新意图生效
            ),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.run, 2)

    # 复读只纠一次：第二拍乙 1 次＋甲 2 次（复读→纠偏重想一次），首拍零触发。
    assert fake_llm.calls.count(DeliberationOutput) == 5
    assert "[引擎] 意图复读，纠偏重想 name=甲" in [r.message for r in caplog.records]
    deliberation_calls = [
        msgs for got, msgs in fake_llm.calls_with_messages if got is DeliberationOutput
    ]
    assert any("甲查台账。" in text for _role, text in deliberation_calls[4])  # 旧稿注入纠偏
    events = [e for e in engine.events().recent(99) if e.kind == "narrative"]
    assert events[1].intention == "乙：乙换一块抹布。；甲：甲核对页码。"
    jia = engine.state().characters["甲"]
    assert jia.standing is not None
    assert jia.standing.text == "甲核对页码。"


def test_repeated_retry_output_adopted_even_if_identical_again(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙先擦桌子。"), _deliberation("甲查台账。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("乙换一块抹布。"),
                _deliberation("甲查台账。"),  # 甲复读
                _deliberation("甲查台账。"),  # 纠偏重想仍逐字相同：无条件采用，不再二纠
            ),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.run, 2)

    # 重想结果无论如何采用：复读告警只出现一次，调用数与上一测试相同。
    assert fake_llm.calls.count(DeliberationOutput) == 5
    repeat_warnings = [r.message for r in caplog.records if "意图复读" in r.message]
    assert repeat_warnings == ["[引擎] 意图复读，纠偏重想 name=甲"]
    events = [e for e in engine.events().recent(99) if e.kind == "narrative"]
    assert events[1].intention == "乙：乙换一块抹布。；甲：甲查台账。"


def test_distinct_intentions_cost_no_repeat_retry(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙先擦桌子。"), _deliberation("甲查台账。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙换一块抹布。"), _deliberation("甲核对页码。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.run, 2)

    # 非复读零额外调用：两拍各两次想法，无纠偏告警。
    assert fake_llm.calls.count(DeliberationOutput) == 4
    assert not any("意图复读" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# 导演纠偏：判定权一并下发意图纠偏，随该角色下一次想法生成注入
# ---------------------------------------------------------------------------


def test_director_correction_reaches_next_deliberation_prompt(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    """脱轨意图的纠偏由导演下发，下一拍随该角色想法生成进提示词，用完即清。"""
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙先擦桌子。"), _deliberation("甲对着窗外发呆。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(
                tension=20,
                corrections=[IntentCorrection(name="甲", directive="翻查台账，确认手稿去向。")],
            ),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙换一块抹布。"), _deliberation("甲翻查台账。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=20),
        ),
    )
    caplog.set_level(logging.INFO, logger="world_engine")
    anyio.run(engine.run, 2)

    assert any(
        "[导演] 意图纠偏下发 甲：翻查台账，确认手稿去向。" in record.message
        for record in caplog.records
    )
    # 拍2 甲（码点序乙先甲后）的想法提示词带上导演指令。
    second = _prompt_texts(fake_llm, DeliberationOutput)[3]
    assert "### 纠偏（导演指令）" in second
    assert "翻查台账，确认手稿去向。" not in second
    assert engine.state().characters["甲"].directive is None  # 一次性：消费即清


def test_director_correction_skips_player_injected_intention(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    """玩家注入的意图优先于导演判定：既不被纠偏，也不被覆盖。"""
    engine = Engine(world_config, fake_llm)
    assert isinstance(engine.inject("甲", "甲按玩家说的做。"), Injected)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙先擦桌子。"),),  # 甲被注入：不耗想法调用
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(
                tension=20,
                corrections=[IntentCorrection(name="甲", directive="改去查台账。")],
            ),
        ),
    )
    caplog.set_level(logging.INFO, logger="world_engine")
    anyio.run(engine.run, 1)

    assert engine.state().characters["甲"].directive is None
    assert not any("意图纠偏下发" in record.message for record in caplog.records)
    event = next(e for e in engine.events() if e.kind == "narrative")
    assert "甲：甲按玩家说的做。" in event.intention


def test_director_correction_unknown_name_warns(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    """名字不在册的纠偏只告警，不落任何状态。"""
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙先擦桌子。"), _deliberation("甲查台账。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(
                tension=20,
                corrections=[IntentCorrection(name="丁", directive="早点回家。")],
            ),
        ),
    )
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.run, 1)

    assert engine.state().characters["甲"].directive is None
    assert any("[导演] 忽略未知名称 name=丁.correction" in r.message for r in caplog.records)


def test_memory_condenses_past_cap(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    tight = world_config.model_copy(update={"memory": MemorySettings(cap=2, condense_keep=1)})
    engine = Engine(tight, fake_llm)
    # 三拍各记一笔（narrative 事件点名全员重想，每拍两次想法调用）；
    # 第三拍后每人 3 条 > cap 2 → 各压缩一次。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            condense_count=2,  # 甲、乙各一次，按声明序入队
        ),
    )
    anyio.run(engine.run, 3)

    for name in ("甲", "乙"):
        memories = engine.state().characters[name].memories
        assert len(memories) == 2
        assert memories[0].text.startswith("[早期记忆摘要]")


def test_memory_failure_aborts_run_after_persisting_beat(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)

    _ = append_notes(engine.state().characters["甲"], ["旧事。"] * 40, engine.state().clock)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )

    with pytest.raises(EngineAbortedError, match="记忆官"):
        anyio.run(engine.run, 1)

    # 叙事已经完成：先落盘再终止，续跑时不会丢掉这一拍。
    assert store.load_state().step == 1
    assert engine.persisted_step == 1
    assert any(e.kind == "narrative" for e in store.load_events().recent(99))
    failure = cast(
        "dict[str, object]", json.loads((tmp_path / "run1" / "failure.json").read_text("utf-8"))
    )
    assert failure["stage"] == "记忆官"
    detail = failure["detail"]
    assert isinstance(detail, str)
    assert "记忆压缩失败" in detail
    assert engine.state().characters["甲"].memories
    assert engine.state().characters["乙"].memories


# ---------------------------------------------------------------------------
# 立法强制与机械闸：终局立线、首拆台阶、时长钳制
# ---------------------------------------------------------------------------


def test_terminal_mainline_mandated_with_retry_mints_new_mainline(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    _ = engine.state().apply_change(
        UpdateGoal(subject="甲", node="main", status="completed", note="已了结")
    )
    fake_llm.enqueue(_deliberation("乙照常做事。"))  # 乙先（码点序）
    fake_llm.enqueue(_deliberation("甲想转线。"))  # 甲缺 new_mainline → 定向重试
    fake_llm.enqueue(_deliberation("甲转线后行动。", mainline="查清楼下大厅的动静。"))  # 甲纠偏补答
    _enqueue_beat(
        fake_llm,
        BeatScript(outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5))),
    )
    anyio.run(engine.run, 1)

    # 缺答一次定向重试：乙 1 次 + 甲 2 次；重试提示词携带立法纠偏文案。
    assert fake_llm.calls.count(DeliberationOutput) == 3
    retry_messages = fake_llm.calls_with_messages[2][1]
    assert any("主线已终局，必须立下新主线" in text for _role, text in retry_messages)
    # 引擎铸 SetMainline 过准入门：新主线落账＋里程碑，旧树整棵归档。
    jia = engine.state().characters["甲"]
    assert jia.goal_tree.main.text == "查清楼下大厅的动静。"
    assert jia.goal_tree.main.status == "active"
    assert jia.goal_history[0].main.text == "目标甲"
    milestones = [e for e in engine.events().recent(99) if e.kind == "goal"]
    assert (milestones[-1].owner_name, milestones[-1].goal_node) == ("甲", "main")
    assert "立下新主线「查清楼下大厅的动静。」" in milestones[-1].result


def test_subgoal_mandate_mints_steps_and_collision_skips(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    caplog.set_level(logging.WARNING, logger="world_engine")
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("乙拆解台阶。", subgoals=("先问清来意。", "再谈交换条件。")),
                _deliberation("甲照常。"),
            ),
        ),
    )
    anyio.run(engine.run, 1)

    # 立项只来自角色本人的宣言。
    yi_tree = engine.state().characters["乙"].goal_tree
    assert [(sub.id, sub.text) for sub in yi_tree.subs] == [
        ("台阶1", "先问清来意。"),
        ("台阶2", "再谈交换条件。"),
    ]
    assert not any("子目标 id 已存在：台阶1" in record.message for record in caplog.records)
    # 甲的树已有子目标：不强制、不铸造。
    assert [sub.id for sub in engine.state().characters["甲"].goal_tree.subs] == ["子甲"]


def test_time_passed_over_cap_clamped_with_warning(
    world_config: WorldConfig, fake_llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    engine = Engine(world_config, fake_llm)
    caplog.set_level(logging.WARNING, logger="world_engine")
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            time_passed=999,  # 裁决虚报长时段：机械闸截断到 120
        ),
    )
    anyio.run(engine.run, 1)

    assert engine.state().clock == 120
    for name in ("甲", "乙"):
        assert engine.state().characters[name].next_free == 120
    assert any("裁决时长超界截断" in record.message for record in caplog.records)


def test_invalid_speaker_revised_before_rendering(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    dirty = "服务员端着水壶过来给两人续水，甲与乙各自道谢。"
    clean = "甲与乙对坐无言，各自拢着茶杯出神，谁也没有先开口。"
    fake_llm.enqueue(_deliberation("乙做事。"))
    fake_llm.enqueue(_deliberation("甲做事。"))
    fake_llm.enqueue(
        SceneDecision(
            time_passed_minutes=12,
            lines=[Speech(speaker="服务员", text=dirty)],
            changes=[MoveSubject(subject="乙", to_location="hall")],
        )
    )
    fake_llm.enqueue(SimulateOutput(narrative=clean))
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=3))
    anyio.run(engine.run, 1)

    # 最终事件干净：叙事全文是重写稿，时长来自修订后的裁决。
    event = next(e for e in engine.events().recent(99) if e.kind == "narrative")
    assert event.prose == clean
    assert engine.state().characters["乙"].location_id == "room"
    assert "服务员" not in event.result
    assert engine.state().clock == 3
    assert fake_llm.calls.count(SceneDecision) == 2  # 初稿与重写稿各核对一次


def test_render_call_failure_aborts_run(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    """正文渲染失败时撤销整拍。"""
    engine = Engine(world_config, fake_llm)
    fake_llm.enqueue(_deliberation("乙做事。"))
    fake_llm.enqueue(_deliberation("甲做事。"))
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=1))
    with pytest.raises(EngineAbortedError, match="叙事者"):
        anyio.run(engine.run, 1)

    assert fake_llm.calls.count(SimulateOutput) == 1  # 无重写调用
    assert not [e for e in engine.events() if e.kind == "narrative"]
    assert engine.state().step == 0


# ---------------------------------------------------------------------------
# 持久化与运行控制
# ---------------------------------------------------------------------------


def _make_store(tmp_path: Path) -> RunStore:
    """创建带 meta.json 的存档目录，模拟从 CLI 启动的新存档。"""
    store = RunStore.create(tmp_path, "run1")
    store.save_meta(
        RunMeta(run_name="run1", config_path=str(tmp_path / "cfg.json"), created_at="t0")
    )
    return store


def test_persisted_step_tracks_disk_not_memory(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.run, 1)
    assert engine.persisted_step == 1

    # 中断场景：第 2 拍只在内存里走完，未落盘——报告口径必须是已落盘的 1。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),  # 叙事点名全员重想
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(engine.advance)
    assert engine.state().step == 2
    assert engine.persisted_step == 1
    assert store.load_state().step == 1
    assert (
        Engine.resume(world_config, fake_llm, RunStore.open(tmp_path, "run1")).persisted_step == 1
    )


def test_director_tension_is_recorded_and_persists(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    every_beat = world_config.model_copy(
        update={"director": DirectorSettings(every=1, act_above=70)}
    )
    engine = Engine(every_beat, fake_llm, store)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=42),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),  # 叙事点名全员重想
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=57),
        ),
    )
    anyio.run(engine.run, 2)

    assert engine.state().last_tension == 57  # 最近一次评估落账
    resumed = Engine.resume(every_beat, fake_llm, RunStore.open(tmp_path, "run1"))
    assert resumed.state().last_tension == 57
    director_prompt = _prompt_texts(fake_llm, DirectorOutput)[0]
    assert "上次评估张力" in director_prompt


def test_persistence_roundtrip(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.run, 1)

    resumed = Engine.resume(world_config, fake_llm, RunStore.open(tmp_path, "run1"))
    assert resumed.state().model_dump() == engine.state().model_dump()
    assert len(resumed.events()) == len(engine.events())


def test_persist_updates_meta_steps(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.run, 1)

    assert store.load_meta().steps == 1  # meta 步数随节拍推进


def test_persist_survives_missing_meta(
    world_config: WorldConfig,
    fake_llm: FakeLLM,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = RunStore.create(tmp_path, "run1")  # 不写 meta.json
    engine = Engine(world_config, fake_llm, store)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.run, 1)

    assert (tmp_path / "run1" / "world.json").exists()  # 主持久化不受簿记失败影响
    assert any("meta" in record.message for record in caplog.records)


def test_persist_writes_state_and_events(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.run, 1)

    root = tmp_path / "run1"
    assert (root / "world.json").exists()
    assert any(event.kind == "narrative" for event in store.load_events())

    # resume 续跑：同连续运行一样，收到上一拍事件的角色重新思考，事件流继续追加。
    first_count = len(store.load_events())
    resumed = Engine.resume(world_config, fake_llm, RunStore.open(tmp_path, "run1"))
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙开始收拾。"), _deliberation("甲取杯子。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(resumed.run, 1)

    assert len(store.load_events()) > first_count
    assert "甲取杯子。" in _prompt_texts(fake_llm, SceneDecision)[-1]


def test_run_stops_when_after_step_returns_quit(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    steps_seen: list[int] = []

    def quit_after_first(_engine: Engine) -> str | None:
        steps_seen.append(_engine.state().step)
        return "quit" if len(steps_seen) == 1 else None

    anyio.run(partial(engine.run, after_step=quit_after_first), 2)
    assert steps_seen == [1]
    assert engine.state().step == 1


def test_forever_runs_until_quit_callback(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )

    def quit_after_two(_engine: Engine) -> str | None:
        return "quit" if _engine.state().step == 2 else None

    anyio.run(partial(engine.run, forever=True, after_step=quit_after_two))
    assert engine.state().step == 2


# ---------------------------------------------------------------------------
# 传播级：loud 事件对邻接场景的透传
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 定时器驱动：advance 的世界级唤醒
# ---------------------------------------------------------------------------


def _schedule(state: WorldState, timer: ScheduleEvent) -> None:
    """走玩家同款准入门排一个定时器；测试排定失败即当场断言。"""
    assert isinstance(state.apply_change(timer), Applied)


def test_timer_before_all_characters_fires_in_empty_beat(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    for name in ("甲", "乙"):
        state.characters[name].next_free = Minutes(30)  # 无人就绪：世界只剩定时器在走
    _schedule(
        state, ScheduleEvent(at=5, text="窗外雷声炸开。", location_id="room", propagation="loud")
    )
    anyio.run(engine.advance)

    # 空场推进：无宣言无编织调用，定时器照常落事件，维护三阶段照跑。
    assert state.step == 1
    assert not state.timers  # 出队即从 timers 移除
    environment = [e for e in engine.events().recent(99) if e.kind == "environment"]
    assert len(environment) == 1
    fired = environment[0]
    assert fired.result == "窗外雷声炸开。"
    assert fired.start == 5  # 时钟先推进到定时时刻，事件才落账
    assert fired.step == 1
    assert fired.owner_name is None
    assert fired.location_id == "room"
    assert fired.propagation == "loud"  # 排定时的传播级随事件透传
    assert fake_llm.calls.count(DeliberationOutput) == 0
    assert fake_llm.calls.count(SimulateOutput) == 0
    assert state.clock == 30  # 拍尾重算推进到下一角色边界


def test_timer_fires_in_same_beat_as_ready_characters(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _schedule(state, ScheduleEvent(at=5, text="挂钟敲了五下。", location_id="room"))
    # 第一拍：时长 5 分钟，拍尾边界（5）与定时器同刻。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    # 第二拍：定时器先出队，narrative 事件随后；导演在 step 2 % every 2 == 0 评估。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),  # 叙事点名全员重想
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(engine.run, 2)

    assert state.step == 2
    assert not state.timers
    beat2 = [e for e in engine.events().recent(99) if e.step == 2]
    assert [e.kind for e in beat2] == ["environment", "narrative"]  # 定时器先落账
    first, second = _prompt_texts(fake_llm, SceneDecision)
    assert "挂钟敲了五下。" not in first
    assert "挂钟敲了五下。" in second
    assert "乙做了事。甲做了事。" not in second
    assert "无人公开发言" in second
    assert beat2[0].result == "挂钟敲了五下。"
    assert beat2[0].start == 5
    assert beat2[1].owner_name is None  # 叙事事件是世界口吻


def test_clock_never_regresses_across_timer_boundary(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _schedule(state, ScheduleEvent(at=15, text="三点的钟声。", location_id="room"))
    # 第一拍时长 10：拍尾边界 10 把定时器（15）夹在中间；第二拍时长 5，
    # 边界正落定时器时刻；第三拍定时器到点出队、场景照常叙事。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=30), _outcome("甲", duration=10)),
            time_passed=10,
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=10), _outcome("甲", duration=10)),
            time_passed=5,
        ),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )

    anyio.run(engine.advance)
    assert state.clock == 10
    anyio.run(engine.advance)
    # 拍尾重算必须把定时器计入边界：若只改拍首，这里会先跳过 15，下一拍再回退。
    assert state.clock == 15
    anyio.run(engine.advance)
    assert state.clock == 20  # 跨拍时钟单调不减

    environment = [e for e in engine.events().recent(99) if e.kind == "environment"]
    assert len(environment) == 1
    assert environment[0].start == 15
    assert environment[0].result == "三点的钟声。"
    assert state.step == 3
    assert not state.timers


def test_same_minute_timers_fire_in_schedule_order(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    for name in ("甲", "乙"):
        state.characters[name].next_free = Minutes(30)
    _schedule(state, ScheduleEvent(at=5, text="先排的闹铃。", location_id="room"))
    _schedule(state, ScheduleEvent(at=5, text="后排的闹铃。", location_id="hall"))
    anyio.run(engine.advance)

    fired = [e for e in engine.events().recent(99) if e.kind == "environment"]
    assert [e.result for e in fired] == ["先排的闹铃。", "后排的闹铃。"]  # 同刻按入队序
    assert {e.location_id for e in fired} == {"room", "hall"}


def test_dangling_location_timer_is_dropped_with_warning(
    world_config: WorldConfig,
    fake_llm: FakeLLM,
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _schedule(state, ScheduleEvent(at=5, text="大厅的吊灯砸了。", location_id="hall"))
    assert isinstance(engine.retire_location("hall"), Applied)  # 地点先退场，定时器悬空
    for name in ("甲", "乙"):
        state.characters[name].next_free = Minutes(30)
    caplog.set_level(logging.WARNING, logger="world_engine")
    anyio.run(engine.advance)

    # 地点悬空：告警丢弃、不落事件、不进维护、不崩溃。
    assert any("到点定时器地点已不存在" in record.message for record in caplog.records)
    assert not state.timers
    assert not [e for e in engine.events().recent(99) if e.kind == "environment"]
    assert state.step == 0
    assert state.clock == 5  # 时钟已推到边界但节拍未完成
    assert fake_llm.calls == []  # 零编织零维护调用


def test_timer_survives_resume_roundtrip(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)
    state = engine.state()
    _schedule(state, ScheduleEvent(at=10, text="烤箱计时器响了。", location_id="room"))
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=10), _outcome("甲", duration=10)),
        ),
    )
    anyio.run(engine.run, 1)

    resumed = Engine.resume(world_config, fake_llm, RunStore.open(tmp_path, "run1"))
    assert [t.at for t in resumed.state().timers] == [10]  # 定时器随存档往返
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙继续倒茶。"), _deliberation("甲继续读书。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
            director=DirectorOutput(tension=10),
        ),
    )
    anyio.run(resumed.advance)

    environment = [e for e in resumed.events().recent(99) if e.kind == "environment"]
    assert len(environment) == 1
    assert environment[0].result == "烤箱计时器响了。"
    assert environment[0].start == 10  # resume 后照常在到点拍落账
    assert resumed.state().step == 2
    assert not resumed.state().timers


# ---------------------------------------------------------------------------
# 定时器生成面：导演排定与玩家 API
# ---------------------------------------------------------------------------


def test_engine_schedule_event_api(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    engine = Engine(world_config, fake_llm)
    assert isinstance(engine.schedule_event(5, "闹铃。", "room", "loud"), Applied)
    assert isinstance(engine.schedule_event(10, "到点开演。", "hall"), Applied)  # 缺省 normal
    timers = engine.state().timers
    assert [(t.at, t.text, t.location_id, t.propagation) for t in timers] == [
        (5, "闹铃。", "room", "loud"),
        (10, "到点开演。", "hall", "normal"),
    ]

    past = engine.schedule_event(0, "已经过去的事。", "room")  # at <= clock（初始 0）拒
    assert isinstance(past, Rejected)
    assert "定时时刻已过" in past.reason
    dangling = engine.schedule_event(10, "悬空地点。", "rooftop")
    assert isinstance(dangling, Rejected)
    assert "未知地点" in dangling.reason
    assert len(engine.state().timers) == 2  # 拒绝路径零副作用


# ---------------------------------------------------------------------------
# 等待通道调度面：挂起、事件匹配唤醒与到期唤醒
# ---------------------------------------------------------------------------


def _wait_deliberation(
    intention: str = "原地等待。",
    *,
    kind: WaitKind = "any",
    location: str | None = None,
    subject: str | None = None,
    offset: int | None = None,
) -> DeliberationOutput:
    """一份带结构化等待的宣言输出；offset 留空即由引擎按缺省上限兜底。"""
    return DeliberationOutput(
        thoughts="等着。",
        intention=intention,
        horizon_minutes=15,
        targets=[],
        wait=WaitSpec(kind=kind, location=location, subject=subject, until_offset=offset),
        new_subgoals=_checks(_CANNED_SUBGOALS),
    )


def _suspend(state: WorldState, name: str, wait: WaitingState) -> None:
    """直接落运行时等待并钉住挂起不变式（next_free=until），供调度面测试。"""
    character = state.characters[name]
    character.waiting = wait
    character.standing = None
    character.next_free = wait.until


def test_wait_deadline_wakes_waiter_at_beat_start(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _suspend(state, "甲", WaitingState(kind="any", location=None, subject=None, until=Minutes(10)))
    state.characters["乙"].next_free = Minutes(10)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙照常做事。"), _deliberation("甲等到点醒来。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.advance)

    # 赴约：死线在拍首唤醒（宣言前），甲与乙同拍宣言、等待清除、时钟越过死线。
    assert state.characters["甲"].waiting is None
    assert fake_llm.calls.count(DeliberationOutput) == 2
    narratives = [e for e in engine.events().recent(99) if e.kind == "narrative"]
    assert [e.start for e in narratives] == [10]
    assert state.step == 1
    assert state.clock == 15


def test_waiter_kind_any_wakes_on_narrative_event(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _suspend(
        state,
        "甲",
        WaitingState(kind="any", location="room", subject=None, until=Minutes(240)),
    )
    # 乙独自行动；甲挂起不宣言，拍尾的 narrative 事件命中 any 等待即唤醒。
    _enqueue_beat(
        fake_llm,
        BeatScript(deliberations=(_deliberation("乙独自做事。"),)),
    )
    anyio.run(engine.advance)

    jia = state.characters["甲"]
    assert jia.waiting is None  # 事件匹配唤醒生效
    assert fake_llm.calls.count(DeliberationOutput) == 1  # 挂起期间零想法调用


def test_lone_waiter_deadline_advances_clock_without_ready_actors(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _suspend(state, "甲", WaitingState(kind="any", location=None, subject=None, until=Minutes(10)))
    state.characters["乙"].next_free = Minutes(30)  # 等待死线是全局最早边界
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("甲赴约。"),),
            outcomes=(_outcome("甲", duration=5),),
        ),
    )
    anyio.run(engine.advance)

    # 挂钟死锁正向钉死：无就绪者、无定时器，advance 仍唤醒等待者并推进时钟。
    assert state.step == 1
    assert state.clock == 15  # 若无到期唤醒，时钟会被钉死在 10
    assert state.characters["甲"].waiting is None
    assert fake_llm.calls.count(DeliberationOutput) == 1


def test_all_waiting_world_wakes_at_fallback_deadline(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    # 第一拍：两人都宣告等待且不报时限——until 走 240 兜底，整拍无事件空拍返回。
    fake_llm.enqueue(_wait_deliberation("乙原地等人。"))
    fake_llm.enqueue(_wait_deliberation("甲原地等人。"))
    anyio.run(engine.advance)

    assert engine.state().step == 0  # 无宣言无编织：空拍提前返回
    assert engine.state().clock == 0
    for name in ("甲", "乙"):
        character = engine.state().characters[name]
        assert character.waiting is not None
        assert character.waiting.until == 240  # 未报 until_offset：缺省上限兜底
        assert character.next_free == 240

    # 第二拍：时钟推到 240 兜底死线，全员到期唤醒、恢复宣言并推进时钟。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙等到了。"), _deliberation("甲等到了。")),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.advance)

    state = engine.state()
    assert state.step == 1
    assert state.clock == 245
    assert state.characters["甲"].waiting is None
    assert state.characters["乙"].waiting is None
    woke = [e for e in engine.events().recent(99) if e.kind == "narrative"]
    assert [e.start for e in woke] == [240]


def test_non_matching_event_elsewhere_keeps_waiter_suspended(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(_three_world(world_config), fake_llm)
    state = engine.state()
    _suspend(
        state,
        "甲",
        WaitingState(kind="action", location="room", subject="乙", until=Minutes(240)),
    )
    state.characters["乙"].next_free = Minutes(240)
    # 丙在 hall 落 action 事件：类别与主体相合、地点不合——甲不醒。
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("丙自顾自做事。"),),
            outcomes=(_outcome("丙", duration=5),),
        ),
    )
    anyio.run(engine.advance)

    jia = state.characters["甲"]
    assert jia.waiting is not None
    assert jia.next_free == 240  # 挂起边界纹丝不动
    assert fake_llm.calls.count(DeliberationOutput) == 1
    simulations = _prompt_texts(fake_llm, SceneDecision)
    assert "- 甲：" not in simulations[0]  # 挂起者不产宣言，大厅叙事看不到甲


def test_suspended_waiter_gets_no_deliberation_calls(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _suspend(
        state,
        "甲",
        WaitingState(kind="environment", location=None, subject=None, until=Minutes(240)),
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation("乙独自做事。"),),  # 甲挂起：想法桶只备乙的一份
            outcomes=(_outcome("乙", duration=5),),
        ),
    )
    anyio.run(engine.advance)

    jia = state.characters["甲"]
    assert jia.waiting is not None
    assert jia.next_free == 240  # 未被 nudge、未被唤醒
    assert fake_llm.calls.count(DeliberationOutput) == 1  # 桶空即证：等待者零想法调用
    assert fake_llm.calls.count(SimulateOutput) == 1  # 只叙事了乙所在的房间场面
    assert state.clock == 5  # 时钟只随乙推进


def test_wait_entry_beat_keeps_next_free_at_deadline(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("乙擦桌子。"),
                _wait_deliberation("甲等到点。", kind="environment", offset=100),
            ),
            outcomes=(_outcome("乙", duration=5),),
        ),
    )
    anyio.run(engine.run, 1)

    jia = engine.state().characters["甲"]
    assert jia.waiting is not None
    assert jia.waiting.until == 100  # clock 0 + until_offset 100
    assert jia.next_free == 100  # 不被同拍失败者 nudge（clock+1）覆写
    assert fake_llm.calls.count(DeliberationOutput) == 2
    simulations = _prompt_texts(fake_llm, SceneDecision)
    assert len(simulations) == 1
    assert "甲等到点。" not in simulations[0]  # 等待不产宣言，甲的意图不进叙事
    assert engine.state().clock == 5  # 拍尾边界取乙的 5，甲的死线不拦本拍


def test_woken_waiter_deliberates_without_wait_and_clears_waiting(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _suspend(
        state,
        "甲",
        WaitingState(kind="environment", location=None, subject=None, until=Minutes(1)),
    )
    state.characters["乙"].next_free = Minutes(1)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("乙照常。"),
                _deliberation("甲醒来行动。"),  # 非 wait 产出：不得残留等待
            ),
            outcomes=(_outcome("乙", duration=5), _outcome("甲", duration=5)),
        ),
    )
    anyio.run(engine.advance)

    jia = state.characters["甲"]
    assert jia.waiting is None
    assert jia.standing is not None  # 正常落了存续打算
    assert fake_llm.calls.count(DeliberationOutput) == 2
    kinds = [e.kind for e in engine.events().recent(99)]
    assert kinds.count("narrative") == 1  # 乙的立法台阶另铸两条 goal 里程碑
    assert state.clock == 6


def test_resume_normalizes_waiting_next_free_to_deadline(
    world_config: WorldConfig, fake_llm: FakeLLM, tmp_path: Path
) -> None:
    store = _make_store(tmp_path)
    engine = Engine(world_config, fake_llm, store)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("乙擦桌子。"),
                _wait_deliberation("甲等到点。", kind="environment", offset=100),
            ),
            outcomes=(_outcome("乙", duration=5),),
        ),
    )
    anyio.run(engine.run, 1)

    # 手改存档：把等待者的 next_free 挪到死线之前，破坏挂起不变式。
    jia_file = tmp_path / "run1" / "characters" / "甲.json"
    edited = CharacterState.model_validate_json(jia_file.read_text("utf-8"))
    edited.next_free = Minutes(3)
    _ = jia_file.write_text(
        json.dumps(edited.model_dump(mode="json"), ensure_ascii=False), encoding="utf-8"
    )

    resumed = Engine.resume(world_config, fake_llm, RunStore.open(tmp_path, "run1"))
    jia = resumed.state().characters["甲"]
    assert jia.waiting is not None  # 等待随存档往返保留
    assert jia.next_free == jia.waiting.until == 100  # resume 规范化回死线


def test_director_skips_subgoals_on_terminal_main(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    _ = state.apply_change(UpdateGoal(subject="甲", node="main", status="completed", note="了结"))
    _ = state.apply_change(UpdateGoal(subject="甲", node="子甲", status="suspended", note="噪声源"))
    verdict = DirectorOutput(
        progress=[
            GoalProgress(name="甲", node="子甲", note="再判一次", status="failed"),
            GoalProgress(name="乙", node="main", note="正常评估", status=None),
        ],
        tension=30,
    )
    result = apply_director_verdict(state, verdict, Minutes(0))
    assert all("子甲" not in u for u in result.applied_updates)
    node = state.characters["甲"].goal_tree.find("子甲")
    assert node is not None
    assert node.status == "suspended"  # 未被改写


def test_director_cannot_fail_protected_goal(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    state.characters["甲"].goal_invincible = True
    verdict = DirectorOutput(
        progress=[GoalProgress(name="甲", node="main", note="试图判败", status="failed")],
        tension=90,
    )

    result = apply_director_verdict(state, verdict, Minutes(0))

    assert result.applied_updates == ()
    assert len(result.rejected_goal_updates) == 1
    assert "不可失败或搁置" in result.rejected_goal_updates[0]
    assert state.characters["甲"].goal_tree.main.status == "active"


def test_world_trigger_fires_on_matching_event(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(world_config, fake_llm)
    state = engine.state()
    state.world_triggers = [
        WorldTrigger(id="信号", kind="any", subject="乙", text="信号到了", location_id="room"),
        WorldTrigger(id="无声", kind="goal", subject="甲", text="不该触发", location_id="room"),
    ]
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            outcomes=(_outcome("乙", duration=5),),
        ),
    )
    anyio.run(engine.run, 1)

    texts = [e.result for e in engine.events().recent(99) if e.kind == "environment"]
    prompt = _prompt_texts(fake_llm, SceneDecision)[0]
    assert "信号到了" not in prompt
    assert "不该触发" not in prompt
    assert any("信号到了" in t for t in texts)  # narrative 事件点名乙：any 触发器命中
    assert not any("不该触发" in t for t in texts)
    remaining = {t.id for t in state.world_triggers}
    assert any(m.text == "信号到了" and m.source_ids for m in state.characters["甲"].memories)
    assert "信号" not in remaining  # 一次性出队
    assert "无声" in remaining  # 未命中者保留


def test_public_named_dialogue_enters_public_record_and_all_witnesses(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(_crowd_world(world_config), fake_llm)
    line = Speech(
        speaker="甲",
        addressee="乙",
        visibility="public",
        act="ask",
        topic="床板处理",
        text="乙，床板怎么处理？",
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=tuple(_deliberation() for _ in range(3)),
            lines=(line,),
            narrative=f"甲对乙说：「{line.text}」",
            director=DirectorOutput(tension=20),
        ),
    )
    anyio.run(engine.run, 1)
    events = list(engine.events())
    narratives = [event for event in events if event.kind == "narrative"]
    assert len(narratives) == 1
    narrative = narratives[0]
    assert narrative.lines == [line]
    assert line.text in narrative.result
    assert line.text in (narrative.prose or "")
    assert not [event for event in events if event.kind == "speech"]
    for name in ("甲", "乙", "丙"):
        assert event_visible_to(narrative, name)
        assert any(line.text in memory.text for memory in engine.state().characters[name].memories)
    assert line.text in _prompt_texts(fake_llm, SimulateOutput)[0]
    assert line.text in _prompt_texts(fake_llm, DirectorOutput)[0]


def test_private_whisper_stays_private_from_public_record_and_director(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(_crowd_world(world_config), fake_llm)
    line = Speech(
        speaker="甲",
        addressee="乙",
        visibility="private",
        act="state",
        topic="秘密",
        text="抽屉里有封信。",
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=tuple(_deliberation() for _ in range(3)),
            lines=(line,),
            narrative="两人低声交换了几句，丙没有听清。",
            director=DirectorOutput(tension=20),
        ),
    )
    anyio.run(engine.run, 1)
    events = list(engine.events())
    narrative = next(event for event in events if event.kind == "narrative")
    assert line.text not in narrative.result
    assert line.text not in (narrative.prose or "")
    assert narrative.lines == []
    private = [event for event in events if event.kind == "speech"]
    assert len(private) == 1
    whisper = private[0]
    assert whisper.visibility == "private"
    assert whisper.lines == [line]
    assert whisper.present_names == ["甲", "乙"]
    assert event_visible_to(whisper, "甲")
    assert event_visible_to(whisper, "乙")
    assert not event_visible_to(whisper, "丙")
    assert any(line.text in memory.text for memory in engine.state().characters["甲"].memories)
    assert any(line.text in memory.text for memory in engine.state().characters["乙"].memories)
    assert not any(line.text in memory.text for memory in engine.state().characters["丙"].memories)
    for schema in (SceneDecision, SimulateOutput, DirectorOutput):
        for prompt in _prompt_texts(fake_llm, schema):
            assert line.text not in prompt


def test_beat_nine_public_exchange_and_departure_never_fake_completion(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    base = _crowd_world(world_config)
    jia = base.characters[0]
    tree = GoalTree(
        main=MainGoal(text="问清床板怎么处理。", close_on_subgoals=True),
        subs=[
            SubGoal(
                id="问清",
                text="听乙说清床板怎么处理。",
                check=SpeechCheck(
                    speaker="乙",
                    audience="甲",
                    act="state",
                    topic="床板处理",
                    terms=[],
                ),
            )
        ],
    )
    config = base.model_copy(
        update={
            "characters": [
                CharacterSpec(
                    card=jia.card,
                    location_id=jia.location_id,
                    goal_tree=tree,
                    retirable=jia.retirable,
                    goal_invincible=jia.goal_invincible,
                ),
                *base.characters[1:],
            ]
        }
    )
    engine = Engine(config, fake_llm)
    ask_bed = Speech(
        speaker="甲",
        addressee="乙",
        visibility="public",
        act="ask",
        topic="床板处理",
        text="乙，床板怎么处理？",
    )
    ask_time = Speech(
        speaker="丙",
        addressee="乙",
        visibility="public",
        act="ask",
        topic="到家时间",
        text="你几点到家？",
    )
    answer_time = Speech(
        speaker="乙",
        addressee="丙",
        visibility="public",
        act="state",
        topic="到家时间",
        text="七点半到家。",
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=tuple(_deliberation() for _ in range(3)),
            lines=(ask_bed, ask_time, answer_time),
            changes=(DepartSubject(actor="乙", subject="乙"),),
            narrative=(
                f"甲问：「{ask_bed.text}」丙问：「{ask_time.text}」"
                f"乙答：「{answer_time.text}」乙随后离场。"
            ),
            director=DirectorOutput(tension=30),
        ),
    )
    anyio.run(engine.run, 1)
    events = list(engine.events())
    narrative = next(event for event in events if event.kind == "narrative")
    assert narrative.lines == [ask_bed, ask_time, answer_time]
    for line in (ask_bed, ask_time, answer_time):
        assert line.text in narrative.result
        assert line.text in (narrative.prose or "")
        assert line.text in _prompt_texts(fake_llm, SimulateOutput)[0]
    assert not [event for event in events if event.kind == "speech"]
    assert not engine.state().characters["乙"].is_present
    assert any(isinstance(change, DepartSubject) for change in narrative.effects)
    tree_now = engine.state().characters["甲"].goal_tree
    assert tree_now.main.status == "active"
    assert tree_now.subs[0].status == "active"
    assert not any(
        event.kind == "goal"
        and event.owner_name == "甲"
        and ("已达成" in event.result or "completed" in event.result)
        for event in events
    )


def test_private_speech_and_rendering_never_enter_shared_history(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    engine = Engine(_crowd_world(world_config), fake_llm)
    engine.state().world_triggers = [
        WorldTrigger(id="铃", kind="speech", subject="甲", text="铃响。", location_id="room")
    ]
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=tuple(_deliberation() for _ in range(3)),
            lines=(
                Speech(
                    speaker="甲",
                    addressee="乙",
                    visibility="private",
                    text="抽屉里有封信。",
                ),
            ),
            changes=(
                SpawnItem(
                    actor="甲",
                    name="盒子",
                    location_id="room",
                    attributes={"私密/密码": "七七八八"},
                ),
            ),
            narrative="甲搬去了月球。",
        ),
    )
    _enqueue_beat(fake_llm, BeatScript(deliberations=tuple(_deliberation() for _ in range(3))))
    anyio.run(engine.run, 2)
    events = list(engine.events())
    number = next(i for i, e in enumerate(events, 1) if e.kind == "speech")
    for name, c in engine.state().characters.items():
        assert (number in {i for m in c.memories for i in m.source_ids}) == (name != "丙")
        assert all("月球" not in m.text for m in c.memories)
        assert c.location_id == "room"
    assert engine.state().world_triggers
    assert engine.state().items["盒子"].attributes["私密/密码"] == "七七八八"
    for e in events:
        if e.visibility == "public":
            assert "七七八八" not in e.model_dump_json()
    for schema in (SceneDecision, SimulateOutput, DirectorOutput):
        for prompt in _prompt_texts(fake_llm, schema):
            assert "抽屉里有封信" not in prompt
            assert "月球" not in prompt
            assert "七七八八" not in prompt
    assert "抽屉里有封信" not in _prompt_texts(fake_llm, DeliberationOutput)[3]


def test_non_adjacent_move_is_rejected_rewritten_without_arrival(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    isolated = world_config.model_copy(
        update={
            "locations": [
                location.model_copy(update={"exits": []}) for location in world_config.locations
            ]
        }
    )
    engine = Engine(isolated, fake_llm)
    fake_llm.enqueue(_deliberation("乙留在房间。"))
    fake_llm.enqueue(_deliberation("甲留在房间。"))
    fake_llm.enqueue(
        SceneDecision(
            lines=[],
            changes=[MoveSubject(subject="乙", to_location="hall")],
            time_passed_minutes=5,
        )
    )
    fake_llm.enqueue(SceneDecision(lines=[], changes=[], time_passed_minutes=2))
    fake_llm.enqueue(SimulateOutput(narrative="乙留在房间里。"))
    anyio.run(engine.run, 1)
    assert engine.state().characters["乙"].location_id == "room"
    assert fake_llm.calls.count(SceneDecision) == 2
    assert "地点不相邻" in _prompt_texts(fake_llm, SceneDecision)[1]
    assert not [event for event in engine.events() if "来到" in event.result]


def test_departure_requires_declared_exit(world_config: WorldConfig, fake_llm: FakeLLM) -> None:
    engine = Engine(world_config, fake_llm)
    engine.state().locations["hall"].attributes["出口"] = "是"
    fake_llm.enqueue(
        SceneDecision(lines=[], changes=[DepartSubject(subject="甲")], time_passed_minutes=1)
    )
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            changes=(MoveSubject(subject="甲", to_location="hall"),),
        ),
    )
    anyio.run(engine.run, 1)
    assert fake_llm.calls.count(SceneDecision) == 2
    assert engine.state().characters["甲"].is_present
    assert engine.state().characters["甲"].location_id == "hall"


@pytest.mark.parametrize(("holder", "completed"), [("甲", False), ("乙", True)])
def test_handoff_requires_named_recipient(
    world_config: WorldConfig, fake_llm: FakeLLM, holder: str, *, completed: bool
) -> None:
    engine = Engine(world_config, fake_llm)
    check = MoveSubject(subject="茶杯", to_location="room", holder="乙")
    plan = DeliberationOutput(
        thoughts="有点渴。",
        intention="找甲拿杯子。",
        new_subgoals=[GoalStep(text="取杯。", check=check)],
    )
    record = f"茶杯交由{holder}持有。"
    progress = GoalProgress(name="乙", node="台阶1", status="completed", evidence=record)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(plan, _deliberation()),
            changes=(check.model_copy(update={"holder": holder, "actor": "甲"}),),
            director=DirectorOutput(progress=[progress, progress]),
        ),
    )
    anyio.run(engine.run, 1)
    step = engine.state().characters["乙"].goal_tree.subs[0]
    assert step.check == check
    assert (step.status == "completed") == completed
    assert sum(
        e.kind == "goal" and "已达成" in e.result and e.goal_node == "台阶1"
        for e in engine.events()
    ) == int(completed)


def test_departure_checked_without_director_and_only_for_witnesses(
    world_config: WorldConfig, fake_llm: FakeLLM
) -> None:
    config = _three_world(world_config).model_copy(
        update={"director": DirectorSettings(every=3, act_above=75)}
    )
    engine = Engine(config, fake_llm)
    check = DepartSubject(subject="甲")
    for _name in ("丙", "乙"):
        fake_llm.enqueue(
            DeliberationOutput(
                thoughts="等甲走。",
                intention="留意门口。",
                new_subgoals=[GoalStep(text="等他走。", check=check)],
            )
        )
    fake_llm.enqueue(_deliberation("离开。"))
    for decision in (
        SceneDecision(lines=[], changes=[], time_passed_minutes=1),
        SceneDecision(lines=[], changes=[check], time_passed_minutes=1),
    ):
        fake_llm.enqueue(decision)
        fake_llm.enqueue(SimulateOutput(narrative="屋里静下来。"))
    anyio.run(engine.run, 1)
    assert DirectorOutput not in fake_llm.calls
    assert engine.state().characters["乙"].goal_tree.subs[0].status == "completed"
    assert engine.state().characters["丙"].goal_tree.subs[0].status == "active"
    assert all(e.step == 1 for e in engine.events())


@pytest.mark.parametrize("evidence", ["我走了。", "按了喇叭。", "甲已离场。"])
def test_dialogue_or_invented_evidence_never_proves_departure(
    world_config: WorldConfig, fake_llm: FakeLLM, evidence: str
) -> None:
    engine = Engine(world_config, fake_llm)
    engine.state().characters["甲"].goal_tree = GoalTree(main=MainGoal(text="开车回家。"))
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(_deliberation(), _deliberation()),
            lines=(Speech(speaker="甲", text="我走了。"), Speech(speaker="乙", text="按了喇叭。")),
            narrative="甲已离场。",
            director=DirectorOutput(
                progress=[GoalProgress(name="甲", status="completed", evidence=evidence)]
            ),
        ),
    )
    anyio.run(engine.run, 1)
    assert engine.state().characters["甲"].is_present
    assert engine.state().characters["甲"].goal_tree.main.status == "active"


@pytest.mark.parametrize("actor", ["乙", "甲"])
def test_waiting_for_actor_requires_witnessed_action(
    world_config: WorldConfig, fake_llm: FakeLLM, actor: str | None
) -> None:
    engine = Engine(world_config, fake_llm)
    _enqueue_beat(
        fake_llm,
        BeatScript(
            deliberations=(
                _deliberation("倒茶。"),
                _wait_deliberation("等乙倒茶。", kind="action", subject="乙", offset=10),
            ),
            lines=(Speech(speaker="乙", text="马上倒。"),),
            changes=(SetAttribute(actor=actor, subject="茶杯", attribute="内容物", value="茶"),),
        ),
    )
    anyio.run(engine.run, 1)
    assert (engine.state().characters["甲"].waiting is None) == (actor == "乙")


@pytest.mark.parametrize("actor", [None, "外人"])
def test_item_action_needs_present_actor(
    world_config: WorldConfig, fake_llm: FakeLLM, actor: str | None
) -> None:
    engine = Engine(world_config, fake_llm)
    fake_llm.enqueue(
        SceneDecision(
            lines=[],
            changes=[SetAttribute(actor=actor, subject="茶杯", attribute="内容物", value="水")],
            time_passed_minutes=3,
        )
    )
    _enqueue_beat(
        fake_llm, BeatScript(deliberations=(_deliberation(), _deliberation()), time_passed=1)
    )
    anyio.run(engine.run, 1)
    assert engine.state().items["茶杯"].attributes.get("内容物") != "水"
    assert fake_llm.calls.count(SceneDecision) == 2
    assert engine.state().clock == 1
