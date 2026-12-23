"""单文件剧本 JSON 加载测试：必填键、引用校验、一房一场景与剧情节拍换算。"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

from world_engine.config import ConfigError, load_config

_BASE: dict[str, object] = {
    "start_clock": "08:00",
    "max_steps": 10,
    "worldview": {"statement": "测试世界观陈述。"},
    "storyteller": {
        "name": "故事讲述者",
        "tendency": "平稳推进，冲突由人物涌现。",
    },
    "relations": {},
    "memory": {"cap": 40, "condense_keep": 5},
    "director": {"every": 2, "act_above": 70},
    "dynamics": {
        "max_characters": 4,
        "max_locations": None,
        "max_items": None,
        "item_lifecycle": True,
    },
    "story": {"arc": "测试剧情脊柱。", "timers": [], "triggers": [], "casting": {}},
    "locations": [
        {
            "id": "room",
            "name": "房间",
            "description": "房间描述。",
            "attributes": {},
            "room": None,
            "neighbors": [],
            "exits": [],
        },
        {
            "id": "hall",
            "name": "大厅",
            "description": "大厅描述。",
            "attributes": {},
            "room": None,
            "neighbors": [],
            "exits": [],
        },
    ],
    "characters": [
        {
            "name": "甲",
            "persona": "甲的人设。",
            "speech_style": None,
            "traits": {},
            "memories": [],
            "location": "room",
            "goal": {
                "main": {"text": "测试主线", "close_on_subgoals": True},
                "steps": [
                    {
                        "text": "完成测试步骤。",
                        "check": {"kind": "depart", "subject": "甲"},
                    }
                ],
            },
            "retirable": True,
            "goal_invincible": False,
        },
        {
            "name": "乙",
            "persona": "乙的人设。",
            "speech_style": None,
            "traits": {},
            "memories": [],
            "location": "room",
            "goal": {
                "main": {"text": "乙的主线", "close_on_subgoals": True},
                "steps": [
                    {
                        "text": "完成测试步骤。",
                        "check": {"kind": "depart", "subject": "甲"},
                    }
                ],
            },
            "retirable": True,
            "goal_invincible": False,
        },
    ],
    "items": [{"name": "茶杯", "location": "room", "holder": "甲", "attributes": {}}],
}


def _config_file(root: Path, payload: dict[str, object] | None = None) -> Path:
    """在临时目录下写出单个剧本 JSON 文件。"""
    path = root / "世界配置.json"
    data = _BASE if payload is None else payload
    _ = path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _mutated() -> dict[str, object]:
    return deepcopy(_BASE)


def _section(payload: dict[str, object], key: str) -> dict[str, object]:
    return cast("dict[str, object]", payload[key])


def _entry(payload: dict[str, object], key: str, index: int) -> dict[str, object]:
    return cast("list[dict[str, object]]", payload[key])[index]


def test_load_config_reads_single_json(tmp_path: Path) -> None:
    config = load_config(_config_file(tmp_path))

    assert config.name == "世界配置"
    assert config.start_minutes() == 8 * 60
    assert config.limits.max_characters == 4
    assert config.limits.max_locations is None
    assert config.policies.item_lifecycle is True
    assert config.memory.cap == 40
    assert config.director.act_above == 70
    assert config.worldview.statement == "测试世界观陈述。"
    assert config.storyteller.name == "故事讲述者"
    assert [spec.card.id for spec in config.locations] == ["room", "hall"]
    assert [spec.card.name for spec in config.characters] == ["甲", "乙"]
    assert config.characters[0].goal_tree.main.text == "测试主线"
    assert config.characters[0].goal_invincible is False
    assert config.items[0].holder == "甲"
    assert config.story.timers == []


@pytest.mark.parametrize(
    "key",
    [
        "start_clock",
        "max_steps",
        "worldview",
        "storyteller",
        "relations",
        "memory",
        "director",
        "dynamics",
        "story",
        "locations",
        "characters",
        "items",
    ],
)
def test_every_top_key_is_required(tmp_path: Path, key: str) -> None:
    payload = _mutated()
    _ = payload.pop(key)
    with pytest.raises(ConfigError, match=key):
        _ = load_config(_config_file(tmp_path, payload))


@pytest.mark.parametrize(
    ("parent", "key"),
    [
        ("worldview", "statement"),
        ("storyteller", "tendency"),
        ("memory", "condense_keep"),
        ("director", "act_above"),
        ("dynamics", "item_lifecycle"),
        ("story", "arc"),
        ("story", "casting"),
    ],
)
def test_nested_keys_are_required(tmp_path: Path, parent: str, key: str) -> None:
    payload = _mutated()
    _ = _section(payload, parent).pop(key)
    with pytest.raises(ConfigError, match=key):
        _ = load_config(_config_file(tmp_path, payload))


@pytest.mark.parametrize(
    ("parent", "key"),
    [
        ("locations", "description"),
        ("locations", "room"),
        ("locations", "exits"),
        ("characters", "persona"),
        ("characters", "speech_style"),
        ("characters", "goal_invincible"),
        ("items", "attributes"),
    ],
)
def test_entity_keys_are_required(tmp_path: Path, parent: str, key: str) -> None:
    payload = _mutated()
    _ = _entry(payload, parent, 0).pop(key)
    with pytest.raises(ConfigError, match=key):
        _ = load_config(_config_file(tmp_path, payload))


def test_goal_invincible_is_parsed(tmp_path: Path) -> None:
    payload = _mutated()
    _entry(payload, "characters", 0)["goal_invincible"] = True
    config = load_config(_config_file(tmp_path, payload))
    assert config.characters[0].goal_invincible is True
    assert config.characters[1].goal_invincible is False


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    payload = _mutated()
    payload["extra"] = 1
    with pytest.raises(ConfigError, match="extra"):
        _ = load_config(_config_file(tmp_path, payload))


def test_duplicate_location_and_character_names_rejected(tmp_path: Path) -> None:
    duplicate_location = _mutated()
    _entry(duplicate_location, "locations", 1)["id"] = "room"
    with pytest.raises(ConfigError, match="地点 id 重复"):
        _ = load_config(_config_file(tmp_path, duplicate_location))

    duplicate_character = _mutated()
    _entry(duplicate_character, "characters", 1)["name"] = "甲"
    with pytest.raises(ConfigError, match="角色名重复"):
        _ = load_config(_config_file(tmp_path, duplicate_character))


@pytest.mark.parametrize(
    ("target", "value", "match"),
    [
        (("characters", 0, "location"), "nowhere", "未知地点"),
        (("items", 0, "holder"), "丙", "未知持有者"),
        (("items", 0, "location"), "nowhere", "未知地点"),
    ],
)
def test_dangling_entity_references_rejected(
    tmp_path: Path, target: tuple[str, int, str], value: str, match: str
) -> None:
    payload = _mutated()
    _entry(payload, target[0], target[1])[target[2]] = value
    with pytest.raises(ConfigError, match=match):
        _ = load_config(_config_file(tmp_path, payload))


def test_dangling_neighbors_and_relations_rejected(tmp_path: Path) -> None:
    neighbor = _mutated()
    _entry(neighbor, "locations", 0)["neighbors"] = ["nowhere"]
    with pytest.raises(ConfigError, match="邻接引用未知地点"):
        _ = load_config(_config_file(tmp_path, neighbor))

    exits = _mutated()
    _entry(exits, "locations", 0)["exits"] = ["nowhere"]
    with pytest.raises(ConfigError, match="出口引用未知地点"):
        _ = load_config(_config_file(tmp_path, exits))

    relation = _mutated()
    relation["relations"] = {"丙": "未知角色的关系。"}
    with pytest.raises(ConfigError, match="剧情关系引用未知角色"):
        _ = load_config(_config_file(tmp_path, relation))


def test_same_room_twice_rejected(tmp_path: Path) -> None:
    payload = _mutated()
    _entry(payload, "locations", 0)["room"] = "同一间房"
    _entry(payload, "locations", 1)["room"] = "同一间房"
    with pytest.raises(ConfigError, match="同一房间不得拆成多个场景"):
        _ = load_config(_config_file(tmp_path, payload))


def test_story_timer_is_relative_to_start_and_duplicate_ids_rejected(tmp_path: Path) -> None:
    payload = _mutated()
    _section(payload, "story")["timers"] = [
        {
            "id": "开席",
            "at": "08:30",
            "text": "开席。",
            "location": "hall",
            "propagation": "loud",
        }
    ]
    config = load_config(_config_file(tmp_path, payload))
    assert config.story.timers[0].at == 30

    _section(payload, "story")["triggers"] = [
        {
            "id": "开席",
            "when": {"kind": "action", "location": "room", "subject": None},
            "text": "重复 id。",
            "location": "hall",
            "propagation": "normal",
        }
    ]
    with pytest.raises(ConfigError, match="剧情节拍 id 重复"):
        _ = load_config(_config_file(tmp_path, payload))


def test_story_timer_equal_to_start_rejected(tmp_path: Path) -> None:
    payload = _mutated()
    _section(payload, "story")["timers"] = [
        {
            "id": "当场",
            "at": "08:00",
            "text": "当场发生。",
            "location": "hall",
            "propagation": "normal",
        }
    ]
    with pytest.raises(ConfigError, match="时刻等于开始时刻"):
        _ = load_config(_config_file(tmp_path, payload))


def test_casting_must_reference_existing_characters(tmp_path: Path) -> None:
    payload = _mutated()
    _section(payload, "story")["casting"] = {"丙": "不存在的角色。"}
    with pytest.raises(ConfigError, match="剧情简报人物不在世界角色中"):
        _ = load_config(_config_file(tmp_path, payload))


def test_capacity_limits_are_enforced(tmp_path: Path) -> None:
    payload = _mutated()
    _section(payload, "dynamics")["max_characters"] = 1
    with pytest.raises(ConfigError, match="角色数 2 超过上限 1"):
        _ = load_config(_config_file(tmp_path, payload))


def test_malformed_json_and_missing_file_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "坏配置.json"
    _ = bad.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError, match="解析失败"):
        _ = load_config(bad)
    with pytest.raises(ConfigError, match="无法读取"):
        _ = load_config(tmp_path / "不存在.json")


@pytest.mark.parametrize(
    ("name", "cast_size", "minutes"),
    [
        ("cafe", 4, [5, 10]),
        ("初雪与来客", 3, [10, 25]),
        ("宵禁与钟声", 5, [5, 10]),
        ("多摆一副碗筷", 5, [3, 11]),
    ],
)
def test_bundled_config_loads(name: str, cast_size: int, minutes: list[int]) -> None:
    config = load_config(Path(__file__).parents[1] / "configs" / f"{name}.json")
    assert config.name == name
    assert len(config.characters) == cast_size
    assert [timer.at for timer in config.story.timers] == minutes


def test_goal_without_steps_rejected(tmp_path: Path) -> None:
    payload = _mutated()
    goal = cast("dict[str, object]", _entry(payload, "characters", 0)["goal"])
    _ = goal.pop("steps")
    with pytest.raises(ConfigError, match="steps"):
        _ = load_config(_config_file(tmp_path, payload))


def test_goal_rejects_unknown_audience(tmp_path: Path) -> None:
    payload = _mutated()
    _entry(payload, "characters", 0)["goal"] = {
        "main": {"text": "归还钥匙", "close_on_subgoals": True},
        "steps": [
            {
                "text": "约定时间",
                "check": {
                    "kind": "speech",
                    "speaker": "甲",
                    "audience": "陌生人",
                    "act": "commit",
                    "topic": "约定时间",
                    "terms": ["明天"],
                },
            }
        ],
    }
    with pytest.raises(ConfigError, match="无效引用"):
        _ = load_config(_config_file(tmp_path, payload))
