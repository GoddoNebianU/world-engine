"""WorldState 状态变更测试：覆盖全部状态变更类型的校验与生效规则。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from world_engine.schemas import (
    AddSubGoal,
    CharacterCard,
    DepartSubject,
    GoalStatus,
    GoalTree,
    LocationCard,
    MainGoal,
    MoveSubject,
    RemoveItem,
    RetireCharacter,
    RetireLocation,
    ScheduleEvent,
    SetAttribute,
    SetMainline,
    SpawnCharacter,
    SpawnItem,
    SpawnLocation,
    SubGoal,
    UpdateGoal,
    WaitSpec,
    WorldLimits,
    WorldPolicies,
    WorldTimer,
    WorldTrigger,
    Worldview,
)
from world_engine.state import (
    Applied,
    CharacterState,
    ItemState,
    LocationState,
    Minutes,
    Rejected,
    StandingIntention,
    WaitingState,
    WorldState,
    absolutize_wait,
    initial_state,
)

if TYPE_CHECKING:
    from world_engine.config import WorldConfig

_CHECK = DepartSubject(subject="甲")


def _state(
    worldview: Worldview | None = None,
    limits: WorldLimits | None = None,
    policies: WorldPolicies | None = None,
) -> WorldState:
    return WorldState(
        day_start_minutes=21 * 60 + 20,
        worldview=worldview,
        limits=limits if limits is not None else WorldLimits(),
        policies=policies if policies is not None else WorldPolicies(),
        locations={
            "room": _loc("room", "房间", exits=["hall"]),
            "hall": _loc("hall", "大厅", exits=["room"]),
        },
        characters={"甲": _char("甲", "room")},
        items={"茶杯": _item("茶杯", "room", "甲")},
    )


def _loc(id_: str, name: str, *, exits: list[str] | None = None) -> LocationState:
    return LocationState(
        id=id_,
        name=name,
        description="描述。",
        attributes={},
        neighbors=[],
        exits=exits or [],
    )


def _char(name: str, location_id: str) -> CharacterState:
    return CharacterState(
        card=CharacterCard(name=name, persona="卡。"),
        goal_tree=GoalTree(main=MainGoal(text="目标。")),
        goal_history=[],
        location_id=location_id,
        next_free=Minutes(0),
        attributes={},
        memories=[],
        standing=None,
        waiting=None,
        directive=None,
        retirable=True,
        goal_invincible=False,
        presence="present",
        departed_at=None,
        last_location_id=None,
        depart_note=None,
    )


def _protected_state() -> WorldState:
    state = _state()
    state.characters["甲"].goal_invincible = True
    return state


def _item(name: str, location_id: str, holder: str | None) -> ItemState:
    return ItemState(
        name=name, location_id=location_id, holder=holder, container=None, attributes={}
    )


def test_update_goal_node_fields_and_unknown_node_rejected() -> None:
    state = _state()
    applied = state.apply_change(
        UpdateGoal(subject="甲", node="main", note="有进展", status="active")
    )
    assert isinstance(applied, Applied)
    assert state.characters["甲"].goal_tree.main.note == "有进展"
    unknown = state.apply_change(UpdateGoal(subject="甲", node="ghost", note="?"))
    assert isinstance(unknown, Rejected)
    empty_subject = state.apply_change(UpdateGoal(subject="路人", node="main", status="failed"))
    assert isinstance(empty_subject, Rejected)


def test_add_subgoal_and_dependency_rules() -> None:
    state = _state()
    assert isinstance(
        state.apply_change(
            AddSubGoal(subject="甲", sub=SubGoal(id="一步", text="先做一步。", check=_CHECK))
        ),
        Applied,
    )
    duplicate = state.apply_change(
        AddSubGoal(subject="甲", sub=SubGoal(id="一步", text="再来一步。", check=_CHECK))
    )
    assert isinstance(duplicate, Rejected)
    dangling = state.apply_change(
        AddSubGoal(
            subject="甲",
            sub=SubGoal(id="二步", text="接着做。", check=_CHECK, requires=["ghost"]),
        )
    )
    assert isinstance(dangling, Rejected)
    chained = state.apply_change(
        AddSubGoal(
            subject="甲",
            sub=SubGoal(id="二步", text="接着做。", check=_CHECK, requires=["一步"]),
        )
    )
    assert isinstance(chained, Applied)


def test_set_mainline_archives_previous_tree() -> None:
    state = _state()
    outcome = state.apply_change(
        SetMainline(
            subject="甲",
            main=MainGoal(text="新主线"),
            subs=[SubGoal(id="s1", text="子一", check=_CHECK)],
        )
    )
    assert isinstance(outcome, Applied)
    tree = state.characters["甲"].goal_tree
    assert tree.main.text == "新主线"
    assert [sub.id for sub in tree.subs] == ["s1"]
    assert state.characters["甲"].goal_history[0].main.text == "目标。"


def test_set_mainline_rejects_dangling_dependencies() -> None:
    state = _state()
    outcome = state.apply_change(
        SetMainline(
            subject="甲",
            main=MainGoal(text="新主线"),
            subs=[SubGoal(id="s1", text="子一", check=_CHECK, requires=["ghost"])],
        )
    )
    assert isinstance(outcome, Rejected)
    assert state.characters["甲"].goal_tree.main.text == "目标。"
    assert not state.characters["甲"].goal_history


def test_protected_character_rejects_failed_or_suspended_main_updates() -> None:
    state = _protected_state()
    blocked: tuple[GoalStatus, ...] = ("failed", "suspended")
    for status in blocked:
        outcome = state.apply_change(
            UpdateGoal(subject="甲", node="main", status=status, note="试图结项。")
        )
        assert isinstance(outcome, Rejected)
        assert "不可失败或搁置" in outcome.reason
        assert state.characters["甲"].goal_tree.main.status == "active"

    completed = state.apply_change(
        UpdateGoal(subject="甲", node="main", status="completed", note="已达成。")
    )
    assert isinstance(completed, Applied)
    assert state.characters["甲"].goal_tree.main.status == "completed"


def test_protected_character_rejects_blocked_subgoal_lifecycle() -> None:
    state = _protected_state()
    blocked: tuple[GoalStatus, ...] = ("failed", "suspended")
    for status in blocked:
        outcome = state.apply_change(
            AddSubGoal(
                subject="甲",
                sub=SubGoal(id=f"新增{status}", text="试图立项。", check=_CHECK, status=status),
            )
        )
        assert isinstance(outcome, Rejected)
        assert "不可失败或搁置" in outcome.reason
        assert state.characters["甲"].goal_tree.find(f"新增{status}") is None

    assert isinstance(
        state.apply_change(
            AddSubGoal(subject="甲", sub=SubGoal(id="子一", text="先做一步。", check=_CHECK))
        ),
        Applied,
    )
    denied = state.apply_change(UpdateGoal(subject="甲", node="子一", status="failed"))
    assert isinstance(denied, Rejected)
    sub = state.characters["甲"].goal_tree.find("子一")
    assert sub is not None
    assert sub.status == "active"
    completed = state.apply_change(UpdateGoal(subject="甲", node="子一", status="completed"))
    assert isinstance(completed, Applied)
    completed_sub = state.characters["甲"].goal_tree.find("子一")
    assert completed_sub is not None
    assert completed_sub.status == "completed"


def test_protected_character_cannot_replace_active_mainline() -> None:
    state = _protected_state()
    denied = state.apply_change(SetMainline(subject="甲", main=MainGoal(text="新主线"), subs=[]))
    assert isinstance(denied, Rejected)
    assert state.characters["甲"].goal_tree.main.text == "目标。"
    assert not state.characters["甲"].goal_history

    _ = state.apply_change(UpdateGoal(subject="甲", node="main", status="completed"))
    blocked_new = state.apply_change(
        SetMainline(
            subject="甲",
            main=MainGoal(text="失败主线", status="failed"),
            subs=[SubGoal(id="子一", text="子一。", check=_CHECK, status="suspended")],
        )
    )
    assert isinstance(blocked_new, Rejected)
    assert state.characters["甲"].goal_tree.main.text == "目标。"

    allowed = state.apply_change(SetMainline(subject="甲", main=MainGoal(text="新主线")))
    assert isinstance(allowed, Applied)
    assert state.characters["甲"].goal_tree.main.text == "新主线"
    assert state.characters["甲"].goal_history[0].main.text == "目标。"


def test_unprotected_character_can_still_fail_mainline() -> None:
    state = _state()
    outcome = state.apply_change(UpdateGoal(subject="甲", node="main", status="failed"))
    assert isinstance(outcome, Applied)
    assert state.characters["甲"].goal_tree.main.status == "failed"


def test_mainline_auto_closes_only_on_clean_sweep() -> None:
    state = _state()
    _ = state.apply_change(
        SetMainline(
            subject="甲",
            main=MainGoal(text="主线", close_on_subgoals=True),
            subs=[
                SubGoal(id="s1", text="子一", check=_CHECK),
                SubGoal(id="s2", text="子二", check=_CHECK),
            ],
        )
    )
    _ = state.apply_change(UpdateGoal(subject="甲", node="s1", status="completed"))
    _ = state.apply_change(UpdateGoal(subject="甲", node="s2", status="failed"))
    # 混合终态：路径走死不冒充达成，主线留给导演与机械兜底裁决。
    assert state.characters["甲"].goal_tree.main.status == "active"
    _ = state.apply_change(UpdateGoal(subject="甲", node="s2", status="completed"))
    assert state.characters["甲"].goal_tree.main.status == "completed"


def test_spawn_character_validates_location_caps_and_duplicates() -> None:
    state = _state(worldview=Worldview(statement="舞台。"), limits=WorldLimits(max_characters=2))
    _ = state.apply_change(
        SpawnCharacter(
            card=CharacterCard(name="乙", persona="卡。"),
            location="room",
            mainline="目标乙",
        )
    )
    assert "乙" in state.characters
    bad_location = state.apply_change(
        SpawnCharacter(
            card=CharacterCard(name="丙", persona="卡。"),
            location="太空",
            mainline="目标丙",
        )
    )
    assert isinstance(bad_location, Rejected)
    over_cap = state.apply_change(
        SpawnCharacter(
            card=CharacterCard(name="丙", persona="卡。"),
            location="room",
            mainline="目标丙",
        )
    )
    assert isinstance(over_cap, Rejected)
    assert "丙" not in state.characters
    duplicate = state.apply_change(
        SpawnCharacter(
            card=CharacterCard(name="乙", persona="另一张卡。"),
            location="room",
            mainline="目标乙",
        )
    )
    assert isinstance(duplicate, Rejected)


def test_retire_character_drops_held_items() -> None:
    state = _state()
    state.characters["乙"] = _char("乙", "room")
    assert isinstance(
        state.apply_change(
            UpdateGoal(subject="甲", node="main", status="suspended", note="收线。")
        ),
        Applied,
    )
    outcome = state.apply_change(RetireCharacter(subject="甲"))
    assert isinstance(outcome, Applied)
    assert "甲" not in state.characters
    assert state.items["茶杯"].holder is None
    assert state.items["茶杯"].location_id == "room"
    unknown = state.apply_change(RetireCharacter(subject="路人"))
    assert isinstance(unknown, Rejected)


def test_retire_character_requires_terminal_mainline_and_keeps_last() -> None:
    state = _state()
    state.characters["乙"] = _char("乙", "room")
    active = state.apply_change(RetireCharacter(subject="甲"))
    assert isinstance(active, Rejected)
    assert "主线仍在进行" in active.reason
    assert isinstance(
        state.apply_change(
            UpdateGoal(subject="甲", node="main", status="suspended", note="收线。")
        ),
        Applied,
    )
    assert isinstance(state.apply_change(RetireCharacter(subject="甲")), Applied)
    last = state.apply_change(RetireCharacter(subject="乙"))
    assert isinstance(last, Rejected)
    assert last.reason == "不能退场最后一名角色"


def test_retire_character_rejects_pinned_by_script() -> None:
    state = _state()
    state.characters["乙"] = _char("乙", "room")
    state.characters["甲"].retirable = False
    outcome = state.apply_change(RetireCharacter(subject="甲"))
    assert isinstance(outcome, Rejected)
    assert outcome.reason == "剧本设定该角色不可退场"
    assert "甲" in state.characters  # 拒绝零副作用
    assert state.characters["乙"].retirable is True  # 未钉住者照常可退
    roundtrip = WorldState.model_validate_json(state.model_dump_json())
    assert roundtrip.characters["甲"].retirable is False  # 存档往返保留钉住


def test_retire_character_archives_and_reserves_name() -> None:
    state = _state()
    state.characters["乙"] = _char("乙", "room")
    state.relations["甲"] = "乙的旧识。"
    assert isinstance(
        state.apply_change(
            UpdateGoal(subject="甲", node="main", status="suspended", note="收线。")
        ),
        Applied,
    )
    outcome = state.apply_change(RetireCharacter(subject="甲"))
    assert isinstance(outcome, Applied)
    assert "甲" in state.retired_characters
    assert "甲" not in state.relations
    respawn = state.apply_change(
        SpawnCharacter(
            card=CharacterCard(name="甲", persona="同名新人。"),
            location="room",
            mainline="重头再来。",
        )
    )
    assert isinstance(respawn, Rejected)  # 退役角色名永久保留，复职走存档目录


def test_retire_location_drops_aimed_world_triggers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = _state()
    state.world_triggers = [
        WorldTrigger(id="t1", text="大厅钟声。", location_id="hall"),
        WorldTrigger(id="t2", text="侧室号角。", location_id="room"),
    ]
    with caplog.at_level(logging.WARNING, logger="world_engine"):
        outcome = state.apply_change(RetireLocation(subject="hall"))
    assert isinstance(outcome, Applied)
    assert [trigger.id for trigger in state.world_triggers] == ["t2"]
    assert any("世界触发器随地点退场丢弃" in record.message for record in caplog.records)


def test_spawn_and_retire_location_rules() -> None:
    state = _state(limits=WorldLimits(max_locations=3))
    spawn = state.apply_change(
        SpawnLocation(card=LocationCard(id="yard", name="院子", description="露天。"))
    )
    assert isinstance(spawn, Applied)
    assert "yard" in state.locations
    over_cap = state.apply_change(
        SpawnLocation(card=LocationCard(id="attic", name="阁楼", description="低矮。"))
    )
    assert isinstance(over_cap, Rejected)
    occupied = state.apply_change(RetireLocation(subject="room"))
    assert isinstance(occupied, Rejected)
    freed = state.apply_change(RetireLocation(subject="hall"))
    assert isinstance(freed, Applied)
    assert "hall" in state.retired_locations
    keep_last = state.apply_change(RetireLocation(subject="yard"))
    assert isinstance(keep_last, Applied)  # 世界至少留一个地点，此处剩 room
    only_one = state.apply_change(RetireLocation(subject="room"))
    assert isinstance(only_one, Rejected)  # 不能清空最后一个地点
    collision = state.apply_change(
        SpawnLocation(card=LocationCard(id="hall", name="新大厅", description="重建。"))
    )
    assert isinstance(collision, Rejected)  # 与归档地点撞名


def test_spawn_and_remove_item_with_caps() -> None:
    state = _state(limits=WorldLimits(max_items=2))
    assert isinstance(
        state.apply_change(SpawnItem(name="啤酒罐", location_id="room", holder="甲")),
        Applied,
    )
    over_cap = state.apply_change(SpawnItem(name="纸巾", location_id="room"))
    assert isinstance(over_cap, Rejected)
    assert isinstance(state.apply_change(RemoveItem(subject="啤酒罐")), Applied)
    assert "啤酒罐" not in state.items
    unknown = state.apply_change(RemoveItem(subject="不存在"))
    assert isinstance(unknown, Rejected)


def test_set_attribute_on_character_and_item() -> None:
    state = _state()
    assert isinstance(
        state.apply_change(SetAttribute(subject="甲", attribute="心情", value="紧张")), Applied
    )
    assert isinstance(
        state.apply_change(SetAttribute(subject="茶杯", attribute="内容物", value="空")), Applied
    )
    assert state.characters["甲"].attributes["心情"] == "紧张"
    assert state.items["茶杯"].attributes["内容物"] == "空"
    outcome = state.apply_change(SetAttribute(subject="丙", attribute="心情", value="平静"))
    assert isinstance(outcome, Rejected)


def test_character_move_rejects_non_adjacent_location_without_side_effects() -> None:
    state = _state()
    state.locations = {
        "kitchen": _loc("kitchen", "厨房", exits=["living_room"]),
        "living_room": _loc("living_room", "客厅", exits=["kitchen", "porch"]),
        "porch": _loc("porch", "门廊", exits=["living_room"]),
    }
    state.characters = {"玛丽": _char("玛丽", "kitchen")}
    state.items = {"茶杯": _item("茶杯", "kitchen", "玛丽")}
    before = state.model_dump_json()
    rejected = state.apply_change(MoveSubject(subject="玛丽", to_location="porch"))
    assert isinstance(rejected, Rejected)
    assert "地点不相邻" in rejected.reason
    assert state.model_dump_json() == before
    assert state.characters["玛丽"].location_id == "kitchen"
    assert state.items["茶杯"].location_id == "kitchen"
    same = state.apply_change(MoveSubject(subject="玛丽", to_location="kitchen"))
    assert isinstance(same, Rejected)
    assert state.model_dump_json() == before
    moved = state.apply_change(MoveSubject(subject="玛丽", to_location="living_room"))
    assert isinstance(moved, Applied)
    assert state.characters["玛丽"].location_id == "living_room"
    assert state.items["茶杯"].location_id == "living_room"
    rebuilt = WorldState.model_validate_json(state.model_dump_json())
    assert rebuilt.locations["kitchen"].exits == ["living_room"]


def test_move_character_by_id_and_name() -> None:
    state = _state()
    assert isinstance(state.apply_change(MoveSubject(subject="甲", to_location="hall")), Applied)
    assert state.characters["甲"].location_id == "hall"
    assert isinstance(state.apply_change(MoveSubject(subject="甲", to_location="房间")), Applied)
    assert state.characters["甲"].location_id == "room"
    with_holder = state.apply_change(MoveSubject(subject="甲", to_location="hall", holder="乙"))
    assert isinstance(with_holder, Rejected)
    unknown = state.apply_change(MoveSubject(subject="甲", to_location="太空"))
    assert isinstance(unknown, Rejected)


def test_move_item_to_holder_follows_holder_location() -> None:
    state = _state()
    _ = state.apply_change(MoveSubject(subject="甲", to_location="hall"))
    assert isinstance(
        state.apply_change(MoveSubject(subject="茶杯", to_location="hall", holder="甲")), Applied
    )
    assert state.items["茶杯"].holder == "甲"
    assert state.items["茶杯"].location_id == "hall"
    bad_holder = state.apply_change(MoveSubject(subject="茶杯", to_location="hall", holder="丙"))
    assert isinstance(bad_holder, Rejected)


def test_format_clock_wraps_midnight() -> None:
    state = _state()
    assert state.format_clock() == "第1天 21:20"
    state.clock = Minutes(60)
    assert state.format_clock() == "第1天 22:20"
    state.day_start_minutes = 23 * 60 + 50
    state.clock = Minutes(20)
    assert state.format_clock() == "第2天 00:10"


def test_snapshot_roundtrip_preserves_everything() -> None:
    state = _state(policies=WorldPolicies(item_lifecycle=False))
    assert isinstance(
        state.apply_change(SetAttribute(subject="茶杯", attribute="内容物", value="啤酒")), Applied
    )
    state.clock = Minutes(75)
    restored = WorldState.model_validate_json(state.model_dump_json())
    assert restored.items["茶杯"].attributes["内容物"] == "啤酒"
    assert restored.policies == WorldPolicies(item_lifecycle=False)
    assert restored.characters["甲"].goal_tree.main.text == "目标。"


def test_initial_state_builds_trees_and_limits_from_config(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    assert state.limits == world_config.limits
    assert state.characters["甲"].goal_tree.subs[0].id == "子甲"
    assert state.characters["甲"].name == "甲"
    assert state.characters["甲"].standing is None  # 开局无存续打算，首次就绪即想法生成


def test_initial_state_seeds_card_memories_at_world_start(world_config: WorldConfig) -> None:
    jia, yi = world_config.characters
    card = jia.card.model_copy(update={"memories": ["更早的旧事。", "较近的旧事。"]})
    config = world_config.model_copy(
        update={"characters": [jia.model_copy(update={"card": card}), yi]}
    )
    state = initial_state(config)
    seeded = state.characters["甲"].memories
    assert [(m.t, m.text) for m in seeded] == [(0, "更早的旧事。"), (0, "较近的旧事。")]
    assert state.characters["乙"].memories == []
    roundtrip = WorldState.model_validate_json(state.model_dump_json())
    assert [m.text for m in roundtrip.characters["甲"].memories] == ["更早的旧事。", "较近的旧事。"]


def test_initial_state_carries_goal_invincible(world_config: WorldConfig) -> None:
    protected = world_config.model_copy(
        update={
            "characters": [
                world_config.characters[0].model_copy(update={"goal_invincible": True}),
                world_config.characters[1],
            ]
        }
    )
    state = initial_state(protected)
    assert state.characters["甲"].goal_invincible is True
    assert state.characters["乙"].goal_invincible is False


def test_initial_state_carries_neighbors_from_config(world_config: WorldConfig) -> None:
    adjacent = world_config.model_copy(
        update={
            "locations": [
                world_config.locations[0].model_copy(update={"neighbors": ["hall"]}),
                world_config.locations[1],
            ]
        }
    )
    state = initial_state(adjacent)
    assert state.locations["room"].neighbors == ["hall"]
    assert state.locations["hall"].neighbors == []


def test_standing_intention_expires_at_horizon() -> None:
    standing = StandingIntention(
        text="穿过大厅上楼。",
        targets=[],
        born=Minutes(0),
        horizon=Minutes(20),
        from_player=False,
    )
    assert not standing.expired_at(Minutes(19))
    assert standing.expired_at(Minutes(20))  # 到期即触发重想
    restored = StandingIntention.model_validate_json(standing.model_dump_json())
    assert restored == standing  # 存续打算随角色档往返


def test_set_attribute_accepts_locations_by_id_and_name() -> None:
    state = _state()
    by_id = state.apply_change(SetAttribute(subject="hall", attribute="氛围", value="紧绷"))
    assert isinstance(by_id, Applied)
    assert state.locations["hall"].attributes["氛围"] == "紧绷"
    by_name = state.apply_change(SetAttribute(subject="大厅", attribute="灯光", value="调暗"))
    assert isinstance(by_name, Applied)
    assert state.locations["hall"].attributes["灯光"] == "调暗"
    unknown = state.apply_change(SetAttribute(subject="不存在", attribute="x", value="y"))
    assert isinstance(unknown, Rejected)


def test_reference_normalization_strips_quote_decorations() -> None:
    state = _state()
    quoted = state.apply_change(SetAttribute(subject="「茶杯」", attribute="剩余", value="半杯"))
    assert isinstance(quoted, Applied)
    assert state.items["茶杯"].attributes["剩余"] == "半杯"
    moved = state.apply_change(MoveSubject(subject="『甲』", to_location="hall"))
    assert isinstance(moved, Applied)
    assert state.characters["甲"].location_id == "hall"
    unknown = state.apply_change(SetAttribute(subject="「不存在」", attribute="x", value="y"))
    assert isinstance(unknown, Rejected)


def test_schedule_event_appends_timer_with_defaults() -> None:
    state = _state()
    outcome = state.apply_change(ScheduleEvent(at=30, text="下午五点炸弹响。", location_id="room"))
    assert isinstance(outcome, Applied)
    assert state.timers == [WorldTimer(at=30, text="下午五点炸弹响。", location_id="room")]
    assert state.timers[0].propagation == "normal"  # 缺省 normal


def test_schedule_event_passes_through_propagation_and_resolves_location_name() -> None:
    state = _state()
    outcome = state.apply_change(
        ScheduleEvent(at=45, text="钟声。", location_id="大厅", propagation="loud")
    )
    assert isinstance(outcome, Applied)
    assert state.timers == [
        WorldTimer(at=45, text="钟声。", location_id="hall", propagation="loud")
    ]  # 按显示名引用时落账规范 id


def test_schedule_event_rejects_past_time_with_zero_side_effect() -> None:
    state = _state()
    state.clock = Minutes(10)
    same_instant = state.apply_change(ScheduleEvent(at=10, text="过时。", location_id="room"))
    assert isinstance(same_instant, Rejected)
    assert same_instant.reason == "定时时刻已过"  # at == clock 同样算已过
    earlier = state.apply_change(ScheduleEvent(at=9, text="更早。", location_id="room"))
    assert isinstance(earlier, Rejected)
    assert earlier.reason == "定时时刻已过"
    assert state.timers == []  # 拒绝零副作用


def test_schedule_event_at_zero_is_schema_valid_but_past_at_clock_zero() -> None:
    state = _state()  # clock 缺省 0：ge=0 边界值在 schema 层合法
    outcome = state.apply_change(ScheduleEvent(at=0, text="开局即触发。", location_id="room"))
    assert isinstance(outcome, Rejected)
    assert outcome.reason == "定时时刻已过"
    assert state.timers == []


def test_schedule_event_rejects_negative_at_at_schema_boundary() -> None:
    with pytest.raises(ValidationError):
        _ = ScheduleEvent(at=-1, text="负时刻。", location_id="room")


def test_schedule_event_rejects_over_cap_at_32() -> None:
    state = _state()
    for i in range(32):
        applied = state.apply_change(
            ScheduleEvent(at=100 + i, text=f"事件{i}。", location_id="room")
        )
        assert isinstance(applied, Applied)
    over_cap = state.apply_change(ScheduleEvent(at=999, text="第33条。", location_id="room"))
    assert isinstance(over_cap, Rejected)
    assert over_cap.reason == "定时器超上限"
    assert len(state.timers) == 32  # 超限那条不落账


def test_schedule_event_rejects_unknown_location() -> None:
    state = _state()
    outcome = state.apply_change(ScheduleEvent(at=10, text="远方。", location_id="太空"))
    assert isinstance(outcome, Rejected)
    assert outcome.reason == "未知地点：太空"
    assert state.timers == []  # 拒绝零副作用


def test_schedule_event_validates_time_before_cap_and_location() -> None:
    state = _state()
    state.clock = Minutes(10)
    # 时刻校验先于地点：已过时刻 + 未知地点，报的是「定时时刻已过」。
    past_and_unknown = state.apply_change(ScheduleEvent(at=5, text="过时。", location_id="太空"))
    assert isinstance(past_and_unknown, Rejected)
    assert past_and_unknown.reason == "定时时刻已过"
    # 上限校验先于地点：满 32 条后未知地点也报「定时器超上限」。
    state.clock = Minutes(0)
    for i in range(32):
        _ = state.apply_change(ScheduleEvent(at=100 + i, text=f"事件{i}。", location_id="room"))
    capped_and_unknown = state.apply_change(
        ScheduleEvent(at=999, text="超限。", location_id="太空")
    )
    assert isinstance(capped_and_unknown, Rejected)
    assert capped_and_unknown.reason == "定时器超上限"
    assert len(state.timers) == 32  # 被拒那条不落账


def test_absolutize_wait_applies_offset_and_keeps_local_location() -> None:
    wait = absolutize_wait(
        WaitSpec(kind="action", location="room", subject="乙", until_offset=30),
        clock=Minutes(100),
        location_id="room",
        log=logging.getLogger("world_engine"),
    )
    assert wait == WaitingState(kind="action", location="room", subject="乙", until=Minutes(130))


def test_absolutize_wait_falls_back_to_default_deadline_without_offset() -> None:
    wait = absolutize_wait(
        WaitSpec(),
        clock=Minutes(100),
        location_id="room",
        log=logging.getLogger("world_engine"),
    )
    assert wait.until == Minutes(340)  # 未报 offset：clock + 缺省上限 240 兜底
    assert wait.kind == "any"
    assert wait.location is None


def test_absolutize_wait_demotes_foreign_location_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="world_engine")
    wait = absolutize_wait(
        WaitSpec(location="hall"),
        clock=Minutes(10),
        location_id="room",
        log=logging.getLogger("world_engine"),
    )
    assert wait.location is None  # 等待只认本地或任何地方，跨场按任何地方处理
    assert wait.until == Minutes(250)
    assert any("等待地点" in record.message for record in caplog.records)


def test_nested_container_moves_with_carrier_and_can_be_unpacked() -> None:
    state = _state()
    state.items["包"] = _item("包", "room", None)
    state.items["车"] = _item("车", "room", None)
    for change in (
        MoveSubject(subject="茶杯", to_location="room", container="包"),
        MoveSubject(subject="包", to_location="room", container="车"),
        MoveSubject(subject="车", to_location="room", holder="甲"),
        MoveSubject(subject="甲", to_location="hall"),
    ):
        assert isinstance(state.apply_change(change), Applied)
    assert state.container_chain("茶杯") == {"茶杯", "包", "车"}
    assert all(i.location_id == "hall" and i.holder == "甲" for i in state.items.values())
    assert isinstance(state.apply_change(MoveSubject(subject="包", to_location="hall")), Applied)
    assert state.items["茶杯"].holder is None
    assert state.items["茶杯"].container == "包"
    assert state.items["车"].holder == "甲"


@pytest.mark.parametrize(
    "change",
    [
        MoveSubject(subject="茶杯", to_location="room", container="茶杯"),
        MoveSubject(subject="包", to_location="room", container="茶杯"),
        MoveSubject(subject="包", to_location="room", container="未知"),
        MoveSubject(subject="茶杯", to_location="room", container="包", holder="甲"),
        MoveSubject(subject="茶杯", to_location="hall", container="包"),
        RemoveItem(subject="包"),
    ],
)
def test_container_rejection_is_atomic(change: MoveSubject | RemoveItem) -> None:
    state = _state()
    state.items["包"] = _item("包", "room", None)
    assert isinstance(
        state.apply_change(MoveSubject(subject="茶杯", to_location="room", container="包")), Applied
    )
    before = state.model_dump()
    assert isinstance(state.apply_change(change), Rejected)
    assert state.model_dump() == before
