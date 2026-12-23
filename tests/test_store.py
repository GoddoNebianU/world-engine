"""目录式存档存储测试：落盘往返、状态重建与玩家手动改档兼容。"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import TYPE_CHECKING, cast

import pytest

from world_engine.events import EventLog, WorldEvent
from world_engine.schemas import (
    RetireCharacter,
    RetireLocation,
    ScheduleEvent,
    StorytellerCard,
    UpdateGoal,
)
from world_engine.state import (
    Applied,
    CharacterState,
    ItemState,
    MemoryEntry,
    Minutes,
    StandingIntention,
    WaitingState,
    initial_state,
)
from world_engine.store import RunMeta, RunStore, StoreError

if TYPE_CHECKING:
    from pathlib import Path

    from world_engine.config import WorldConfig
    from world_engine.state import WorldState


def _save(tmp_path: Path, world_config: WorldConfig) -> tuple[RunStore, WorldState]:
    store = RunStore.create(tmp_path, "run1")
    store.save_meta(
        RunMeta(run_name="run1", config_path=str(tmp_path / "cfg.json"), created_at="t0")
    )
    state = initial_state(world_config)
    return store, state


def _wind_down(state: WorldState, name: str) -> None:
    """把主线挂起，让角色可退：退场准入门要求主线终局。"""
    assert isinstance(
        state.apply_change(
            UpdateGoal(subject=name, node="main", status="suspended", note="收线。")
        ),
        Applied,
    )


def test_persist_and_rebuild_roundtrip(tmp_path: Path, world_config: WorldConfig) -> None:
    store, state = _save(tmp_path, world_config)
    _ = state.apply_change(UpdateGoal(subject="甲", node="main", note="起步"))
    state.clock = Minutes(42)
    state.step = 3
    store.persist_state(state)

    rebuilt = store.load_state()
    assert rebuilt.clock == 42
    assert rebuilt.step == 3
    assert rebuilt.characters["甲"].goal_tree.main.note == "起步"
    assert rebuilt.model_dump() == state.model_dump()


def test_goal_invincible_roundtrip_and_old_save_default(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    state.characters["甲"].goal_invincible = True
    store.persist_state(state)
    assert store.load_state().characters["甲"].goal_invincible is True

    path = tmp_path / "run1" / "characters" / "甲.json"
    data = cast("dict[str, object]", json.loads(path.read_text("utf-8")))
    _ = data.pop("goal_invincible")
    _ = path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert store.load_state().characters["甲"].goal_invincible is False


def test_save_layout_is_one_file_per_entity(tmp_path: Path, world_config: WorldConfig) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    root = tmp_path / "run1"
    assert (root / "world.json").exists()
    assert (root / "items.json").exists()
    assert (root / "characters" / "甲.json").exists()
    assert (root / "characters" / "乙.json").exists()
    assert (root / "locations" / "room.json").exists()
    assert store.load_state().clock == 0
    # 中文以明文落盘，用户可直接编辑。
    assert "测试角色甲。" in (root / "characters" / "甲.json").read_text("utf-8")


def test_user_file_edits_take_effect_on_rebuild(tmp_path: Path, world_config: WorldConfig) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    # 用户在运行间隙手改角色文件：换目标、挪位置（以明文 JSON 重写）。
    path = tmp_path / "run1" / "characters" / "甲.json"
    character = CharacterState.model_validate_json(path.read_text("utf-8"))
    tree = character.goal_tree.model_copy(
        update={"main": character.goal_tree.main.model_copy(update={"text": "玩家改写的主线"})}
    )
    edited = character.model_copy(update={"goal_tree": tree, "location_id": "hall"})
    _ = path.write_text(
        json.dumps(edited.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rebuilt = store.load_state()
    assert rebuilt.characters["甲"].goal_tree.main.text == "玩家改写的主线"
    assert rebuilt.characters["甲"].location_id == "hall"


def test_rebuild_rejects_dangling_references_with_file_names(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    path = tmp_path / "run1" / "characters" / "甲.json"
    character = CharacterState.model_validate_json(path.read_text("utf-8"))
    edited = character.model_copy(update={"location_id": "nowhere"})
    _ = path.write_text(
        json.dumps(edited.model_dump(mode="json"), ensure_ascii=False), encoding="utf-8"
    )

    with pytest.raises(StoreError, match=r"甲\.json"):
        _ = store.load_state()


def test_retired_location_is_archived_and_renderable(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    _ = state.apply_change(RetireLocation(subject="hall"))
    store.persist_state(state)

    rebuilt = store.load_state()
    assert "hall" not in rebuilt.locations
    assert "hall" in rebuilt.retired_locations
    assert (tmp_path / "run1" / "retired" / "locations" / "hall.json").exists()


def test_retired_entities_stay_retired_across_resume(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    # 真实跑每拍落盘：退役发生在持久化之后，残留文件必须在下次落盘时清掉。
    _wind_down(state, "甲")
    assert isinstance(state.apply_change(RetireCharacter(subject="甲")), Applied)
    assert isinstance(state.apply_change(RetireLocation(subject="hall")), Applied)
    store.persist_state(state)

    rebuilt = store.load_state()
    assert "甲" not in rebuilt.characters
    assert "乙" in rebuilt.characters
    assert "甲" in rebuilt.retired_characters
    assert "hall" not in rebuilt.locations
    assert "hall" in rebuilt.retired_locations
    assert not (tmp_path / "run1" / "characters" / "甲.json").exists()
    assert not (tmp_path / "run1" / "locations" / "hall.json").exists()
    assert (tmp_path / "run1" / "retired" / "characters" / "甲.json").exists()


def test_retired_character_is_archived_and_rebuildable(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    _wind_down(state, "甲")
    assert isinstance(state.apply_change(RetireCharacter(subject="甲")), Applied)
    store.persist_state(state)

    rebuilt = store.load_state()
    assert "甲" not in rebuilt.characters
    assert "甲" in rebuilt.retired_characters
    assert rebuilt.retired_characters["甲"].card.name == "甲"
    assert (tmp_path / "run1" / "retired" / "characters" / "甲.json").exists()


def test_rebuild_rejects_active_retired_character_overlap(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    _wind_down(state, "甲")
    assert isinstance(state.apply_change(RetireCharacter(subject="甲")), Applied)
    store.persist_state(state)
    # 手改存档把归档角色复制回活跃目录：同名双载必须在重建时报错。
    retired_file = tmp_path / "run1" / "retired" / "characters" / "甲.json"
    _ = (tmp_path / "run1" / "characters" / "甲.json").write_text(
        retired_file.read_text("utf-8"), encoding="utf-8"
    )

    with pytest.raises(StoreError, match=r"甲 同时出现"):
        _ = store.load_state()


def test_rebuild_rejects_active_retired_location_overlap(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    assert isinstance(state.apply_change(RetireLocation(subject="hall")), Applied)
    store.persist_state(state)
    # 手改存档把归档地点复制回活跃目录：同名双载必须在重建时报错。
    retired_file = tmp_path / "run1" / "retired" / "locations" / "hall.json"
    _ = (tmp_path / "run1" / "locations" / "hall.json").write_text(
        retired_file.read_text("utf-8"), encoding="utf-8"
    )

    with pytest.raises(StoreError, match=r"hall"):
        _ = store.load_state()


def test_storyteller_persists_and_rebuilds(tmp_path: Path, world_config: WorldConfig) -> None:
    told = world_config.model_copy(
        update={"storyteller": StorytellerCard(name="冷面史官", tendency="克制冷峻。")}
    )
    store, state = _save(tmp_path, told)
    store.persist_state(state)

    rebuilt = store.load_state()
    assert rebuilt.storyteller is not None
    assert rebuilt.storyteller.name == "冷面史官"
    assert rebuilt.storyteller.tendency == "克制冷峻。"


def test_world_file_without_storyteller_key_loads_as_none(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    # 旧版存档的 world.json 没有该键：手写一份旧格式仍可加载。
    _ = (tmp_path / "run1" / "world.json").write_text(
        '{"clock": 0, "day_start_minutes": 1280, "step": 0}', encoding="utf-8"
    )

    assert store.load_state().storyteller is None


def test_open_requires_core_files(tmp_path: Path) -> None:
    with pytest.raises(StoreError):
        _ = RunStore.open(tmp_path, "no-such-save")


def test_legacy_listener_event_migrates_without_widening_visibility(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, _state = _save(tmp_path, world_config)
    root = tmp_path / "run1"
    legacy_private = {
        "start": 0,
        "step": 1,
        "kind": "speech",
        "owner_name": "甲",
        "intention": "",
        "result": "私下说。",
        "location_id": "room",
        "influenced_names": ["乙"],
        "visibility": "private",
        "present_names": ["甲", "乙"],
        "lines": [
            {
                "speaker": "甲",
                "listener": "乙",
                "text": "私下说。",
                "act": "state",
                "topic": "秘密",
            }
        ],
    }
    legacy_public = {
        "start": 1,
        "step": 2,
        "kind": "narrative",
        "owner_name": None,
        "intention": "",
        "result": "甲：「公开说。」",
        "location_id": "room",
        "influenced_names": ["甲", "乙"],
        "visibility": "public",
        "present_names": ["甲", "乙"],
        "lines": [
            {
                "speaker": "甲",
                "listener": None,
                "text": "公开说。",
                "act": "state",
                "topic": "公开事项",
            }
        ],
    }
    path = root / "events.jsonl"
    _ = path.write_text(
        json.dumps(legacy_private, ensure_ascii=False)
        + "\n"
        + json.dumps(legacy_public, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    loaded = list(store.load_events())
    private_line = loaded[0].lines[0]
    public_line = loaded[1].lines[0]
    assert private_line.addressee == "乙"
    assert private_line.visibility == "private"
    assert public_line.addressee is None
    assert public_line.visibility == "public"
    dumped = private_line.model_dump_json()
    assert '"listener"' not in dumped
    assert '"addressee":"乙"' in dumped
    assert '"visibility":"private"' in dumped


def test_new_save_starts_with_empty_event_log(tmp_path: Path, world_config: WorldConfig) -> None:
    store, state = _save(tmp_path, world_config)
    path = tmp_path / "run1" / "events.jsonl"
    assert path.exists()
    assert len(store.load_events()) == 0
    store.persist_state(state)
    assert len(store.load_events()) == 0


def test_open_recovers_save_interrupted_before_first_event(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    path = tmp_path / "run1" / "events.jsonl"
    _ = path.unlink()

    reopened = RunStore.open(tmp_path, "run1")
    assert len(reopened.load_events()) == 0
    assert reopened.load_state().step == 0
    assert reopened.flush_events(EventLog()) == 0
    assert path.exists()


def test_create_refuses_existing_directory(tmp_path: Path, world_config: WorldConfig) -> None:
    _store, _state = _save(tmp_path, world_config)
    with pytest.raises(StoreError, match="同名存档"):
        _ = RunStore.create(tmp_path, "run1")


def test_store_initializes_git_and_commits_changes(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    store.commit("step 0 21:20")
    root = tmp_path / "run1"

    assert (root / ".git").is_dir()
    assert (root / ".gitignore").read_text("utf-8") == "run.log\n*.tmp\n"
    git = shutil.which("git")
    assert git is not None
    log = subprocess.run(  # noqa: S603 — 测试内固定参数
        [git, "-C", str(root), "log", "--format=%s"],
        capture_output=True,
        check=True,
        text=True,
    )
    assert log.stdout.strip() == "step 0 21:20"

    store.commit("没有变化")
    again = subprocess.run(  # noqa: S603
        [git, "-C", str(root), "log", "--format=%s"],
        capture_output=True,
        check=True,
        text=True,
    )
    assert again.stdout.strip() == "step 0 21:20"


def test_failure_record_is_written_and_cleared(tmp_path: Path, world_config: WorldConfig) -> None:
    store, _state = _save(tmp_path, world_config)
    store.write_failure(RuntimeError("boom"), step=2, clock=30)
    path = tmp_path / "run1" / "failure.json"

    record = cast("dict[str, object]", json.loads(path.read_text("utf-8")))
    assert record["type"] == "RuntimeError"
    assert record["detail"] == "boom"
    assert record["step"] == 2
    assert record["clock"] == 30
    traceback_text = record["traceback"]
    assert isinstance(traceback_text, str)
    assert "RuntimeError: boom" in traceback_text

    store.clear_failure()
    assert not path.exists()


def test_location_neighbors_survive_roundtrip(tmp_path: Path, world_config: WorldConfig) -> None:
    adjacent = world_config.model_copy(
        update={
            "locations": [
                world_config.locations[0].model_copy(update={"neighbors": ["hall"]}),
                world_config.locations[1],
            ]
        }
    )
    store, state = _save(tmp_path, adjacent)
    store.persist_state(state)

    rebuilt = store.load_state()
    assert rebuilt.locations["room"].neighbors == ["hall"]
    assert rebuilt.locations["hall"].neighbors == []


def test_location_file_without_neighbors_key_loads_empty(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    # 旧版存档的地点文件没有该键：手写一份旧格式仍可加载。
    _ = (tmp_path / "run1" / "locations" / "room.json").write_text(
        '{"id": "room", "name": "房间", "description": "一个安静的房间。"}', encoding="utf-8"
    )

    assert store.load_state().locations["room"].neighbors == []


def test_timers_survive_roundtrip(tmp_path: Path, world_config: WorldConfig) -> None:
    store, state = _save(tmp_path, world_config)
    assert isinstance(
        state.apply_change(
            ScheduleEvent(
                at=480, text="下午四点整，钟声敲响。", location_id="hall", propagation="loud"
            )
        ),
        Applied,
    )
    store.persist_state(state)

    rebuilt = store.load_state()
    assert rebuilt.timers == state.timers
    assert rebuilt.timers[0].location_id == "hall"
    assert rebuilt.timers[0].propagation == "loud"


def test_world_file_without_timers_key_loads_empty(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    # 旧版存档的 world.json 没有该键：手写一份旧格式仍可加载。
    _ = (tmp_path / "run1" / "world.json").write_text(
        '{"clock": 0, "day_start_minutes": 1280, "step": 0}', encoding="utf-8"
    )

    assert store.load_state().timers == []


def test_rebuild_rejects_dangling_timer_location(tmp_path: Path, world_config: WorldConfig) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    # 用户手改 world.json：定时器指向不存在的地点，重建时报出文件与字段。
    _ = (tmp_path / "run1" / "world.json").write_text(
        json.dumps(
            {
                "clock": 0,
                "day_start_minutes": 1280,
                "step": 0,
                "timers": [{"at": 120, "text": "钟声。", "location_id": "nowhere"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(StoreError, match=r"world\.json 定时器指向未知地点 nowhere"):
        _ = store.load_state()


def test_relations_survive_roundtrip(tmp_path: Path, world_config: WorldConfig) -> None:
    related = world_config.model_copy(update={"relations": {"甲": "乙的旧识。"}})
    store, state = _save(tmp_path, related)
    assert state.relations == {"甲": "乙的旧识。"}
    store.persist_state(state)

    rebuilt = store.load_state()
    assert rebuilt.relations == {"甲": "乙的旧识。"}


def test_world_file_without_relations_key_loads_empty(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    # 旧版存档的 world.json 没有该键：手写一份旧格式仍可加载。
    _ = (tmp_path / "run1" / "world.json").write_text(
        '{"clock": 0, "day_start_minutes": 1280, "step": 0}', encoding="utf-8"
    )

    assert store.load_state().relations == {}


def test_waiting_survives_roundtrip(tmp_path: Path, world_config: WorldConfig) -> None:
    store, state = _save(tmp_path, world_config)
    state.characters["甲"].waiting = WaitingState(
        kind="action", location="room", subject="乙", until=Minutes(240)
    )
    store.persist_state(state)

    rebuilt = store.load_state()
    assert rebuilt.characters["甲"].waiting == WaitingState(
        kind="action", location="room", subject="乙", until=Minutes(240)
    )


def test_character_file_without_waiting_key_loads_none(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    store, state = _save(tmp_path, world_config)
    store.persist_state(state)
    # 旧版存档的角色文件没有该键：去掉后再加载仍兼容，零迁移。
    path = tmp_path / "run1" / "characters" / "甲.json"
    edited = CharacterState.model_validate_json(path.read_text("utf-8")).model_dump(mode="json")
    edited.pop("waiting")
    _ = path.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")

    assert store.load_state().characters["甲"].waiting is None


def test_director_directive_and_player_origin_survive_roundtrip(
    tmp_path: Path, world_config: WorldConfig
) -> None:
    """待消费的纠偏指令与「玩家注入」标记随角色文件落盘：resume 后不重判、不丢指令。"""
    store, state = _save(tmp_path, world_config)
    state.characters["甲"].directive = "翻查台账，确认手稿去向。"
    state.characters["乙"].standing = StandingIntention(
        text="乙按玩家说的做。",
        born=Minutes(0),
        horizon=Minutes(30),
        from_player=True,
    )
    store.persist_state(state)

    rebuilt = store.load_state()
    assert rebuilt.characters["甲"].directive == "翻查台账，确认手稿去向。"
    standing = rebuilt.characters["乙"].standing
    assert standing is not None
    assert standing.from_player is True


@pytest.mark.parametrize("number", [0, 1, 2])
def test_load_rejects_private_or_missing_memory_source(
    tmp_path: Path, world_config: WorldConfig, number: int
) -> None:
    store, state = _save(tmp_path, world_config)
    events = EventLog()
    events.append(
        WorldEvent(
            start=Minutes(0),
            step=1,
            owner_name="乙",
            kind="action",
            visibility="private",
            intention="",
            result="秘密。",
            location_id="room",
        )
    )
    _ = store.flush_events(events)
    state.characters["甲"].memories = [
        MemoryEntry(t=Minutes(0), text="秘密。", source_ids=(number,))
    ]
    store.persist_state(state)
    with pytest.raises(StoreError, match="记忆来源"):
        _ = store.load_state()


def test_container_roundtrip_rejects_cycle(tmp_path: Path, world_config: WorldConfig) -> None:
    store, state = _save(tmp_path, world_config)
    state.items["箱"] = ItemState(name="箱", location_id="room")
    state.items["袋"] = ItemState(name="袋", location_id="room", container="箱")
    store.persist_state(state)
    rebuilt = store.load_state()
    assert rebuilt.items["袋"].container == "箱"
    rebuilt.items["箱"].container = "袋"
    store.persist_state(rebuilt)
    with pytest.raises(StoreError):
        _ = store.load_state()
