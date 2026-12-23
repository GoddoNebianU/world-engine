"""追加式事件流与感知过滤器的单元测试。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from world_engine.events import EventLog, WorldEvent, event_visible_to, render_events
from world_engine.state import Minutes

if TYPE_CHECKING:
    from pathlib import Path

    from world_engine.schemas import Visibility


def _event(  # noqa: PLR0913
    step: int,
    location: str,
    owner: str,
    influenced: list[str],
    visibility: Visibility = "public",
    *,
    present: list[str] | None = None,
    nearby: list[str] | None = None,
) -> WorldEvent:
    return WorldEvent(
        start=Minutes(step * 10),
        end=None,
        step=step,
        kind="action",
        owner_name=owner,
        intention="做事",
        result="做成了",
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id=location,
        influenced_names=influenced,
        visibility=visibility,
        propagation="normal",
        goal_node=None,
        present_names=[owner, *influenced] if present is None else present,
        nearby_names=nearby or [],
    )


def test_append_and_recent_order() -> None:
    log = EventLog()
    log.append(_event(1, "room", "甲", []))
    log.append(_event(2, "room", "乙", []))
    log.append(_event(3, "hall", "甲", []))
    assert len(log) == 3
    assert [e.step for e in log.recent(2)] == [2, 3]


def test_iter_yields_all_events_oldest_first() -> None:
    log = EventLog([_event(1, "room", "甲", [])])
    log.append(_event(2, "room", "乙", []))

    assert [e.step for e in log] == [1, 2]


def test_perceive_filters_by_frozen_audience_or_influence() -> None:
    log = EventLog()
    log.append(_event(1, "room", "甲", [], present=["丙"]))
    log.append(_event(2, "hall", "乙", ["丙"], present=["丁"], nearby=["丙"]))
    log.append(_event(3, "room", "甲", ["丙"], present=[]))
    visible = log.perceive("丙")
    assert [e.step for e in visible] == [1, 2, 3]
    outsider = log.perceive("丁")
    assert [e.step for e in outsider] == [2]


def test_perceive_respects_limit() -> None:
    log = EventLog()
    for step in range(1, 6):
        log.append(_event(step, "room", "甲", [], present=["乙"]))
    assert [e.step for e in log.perceive("乙", limit=2)] == [4, 5]


def test_perceive_hides_private_events_from_bystanders() -> None:
    log = EventLog()
    log.append(_event(1, "room", "甲", [], visibility="private", present=["乙"]))
    log.append(_event(2, "room", "甲", ["乙"], visibility="private", present=["乙"]))
    assert [e.step for e in log.perceive("乙")] == [2]
    assert [e.step for e in log.perceive("甲")] == [1, 2]


def test_flush_appends_only_unflushed_and_load_roundtrips(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    log = EventLog()
    log.append(_event(1, "room", "甲", []))
    assert log.flush(path) == 1
    log.append(_event(2, "room", "乙", []))
    assert log.flush(path) == 1
    assert log.flush(path) == 0
    loaded = EventLog.load(path)
    assert [e.step for e in loaded.recent(99)] == [1, 2]
    assert loaded.unflushed() == []


def test_render_events_renders_speech_with_recipients() -> None:
    speech = WorldEvent(
        start=Minutes(0),
        end=None,
        step=1,
        kind="speech",
        owner_name="乙",
        intention="乙，等等。",
        result="乙，等等。",
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id="room",
        influenced_names=["甲"],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=["甲", "乙"],
        nearby_names=[],
    )
    alone = speech.model_copy(
        update={
            "owner_name": "甲",
            "influenced_names": [],
            "intention": "自言自语。",
            "result": "自言自语。",
        }
    )
    lines = render_events([speech, alone], {"room": "房间"}).split("\n")
    assert "[回合1｜房间] 乙：对甲说：乙，等等。" in lines
    assert "[回合1｜房间] 甲：开口说：自言自语。" in lines  # 无接收者：对全场或自言自语


def test_render_events_shows_owner_location_and_arrow() -> None:
    events = [_event(1, "room", "甲", [])]
    environment = WorldEvent(
        start=Minutes(0),
        end=None,
        step=1,
        kind="environment",
        owner_name=None,
        intention="闭馆",
        result="闭馆",
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id="room",
        influenced_names=["甲"],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=["甲"],
        nearby_names=[],
    )
    rendered = render_events([*events, environment], {"room": "房间"})
    lines = rendered.split("\n")
    assert "甲" in lines[0]
    assert "房间" in lines[0]
    assert "→" in lines[0]  # 意图与结果不同时带箭头
    assert "（世界）" in lines[1]
    assert "→" not in lines[1]  # 意图与结果相同时不重复渲染箭头


def test_render_events_clips_long_texts_when_asked() -> None:
    long_event = WorldEvent(
        start=Minutes(0),
        end=None,
        step=1,
        kind="action",
        owner_name="甲",
        intention="短意图",
        result="长" * 200,
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id="room",
        influenced_names=[],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=["甲"],
        nearby_names=[],
    )
    full = render_events([long_event], {"room": "房间"})
    assert "长" * 200 in full  # 默认渲染全文
    clipped = render_events([long_event], {"room": "房间"}, clip=80)
    assert "长" * 81 not in clipped  # 提示词重放口径：正文截断，只留梗概
    assert "长" * 80 + "…" in clipped
    assert "短意图" in clipped  # 短内容不受截断影响


# ---------------------------------------------------------------------------
# 传播级：loud 隔处渲染
# ---------------------------------------------------------------------------


def _boom(step: int, location: str, result: str) -> WorldEvent:
    """构造一条环境事件，供 loud 隔处渲染测试使用。"""
    return WorldEvent(
        start=Minutes(step * 10),
        end=None,
        step=step,
        kind="environment",
        owner_name=None,
        intention="一声巨响",
        result=result,
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id=location,
        influenced_names=[],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=[],
        nearby_names=[],
    )


def test_world_event_rejects_missing_and_malformed_propagation() -> None:
    missing = _event(1, "room", "甲", []).model_dump()
    missing.pop("propagation")
    with pytest.raises(ValidationError):
        _ = WorldEvent.model_validate(missing)
    loud = _event(1, "hall", "甲", []).model_dump()
    loud["propagation"] = "loud"
    assert WorldEvent.model_validate(loud).propagation == "loud"
    for malformed in ("LOUD", 1):
        bad = _event(1, "room", "甲", []).model_dump()
        bad["propagation"] = malformed
        with pytest.raises(ValidationError):
            _ = WorldEvent.model_validate(bad)


def test_render_events_loud_from_prefixes_and_clips_adjacent_events() -> None:
    boom = _boom(1, "hall", "响" * 200)
    rendered = render_events(
        [boom, _event(1, "room", "甲", [])],
        {"room": "房间", "hall": "大厅"},
        loud_from=frozenset({"hall"}),
    )
    lines = rendered.split("\n")
    assert "（隔处传来）" in lines[0]  # 隔处动静行首带前缀
    assert "响" * 80 + "…" in lines[0]  # 强制截断 80 字：未传 clip 也截
    assert "响" * 81 not in lines[0]
    assert "（隔处传来）" not in lines[1]  # 本地点事件不带前缀
    assert "做成了" in lines[1]  # 本地点渲染不受 loud_from 影响


def test_render_events_full_step_does_not_exempt_adjacent_clipping() -> None:
    local = WorldEvent(
        start=Minutes(50),
        end=None,
        step=5,
        kind="action",
        owner_name="甲",
        intention="细看",
        result="细" * 200,
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id="room",
        influenced_names=[],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=["甲"],
        nearby_names=[],
    )
    adjacent = _boom(5, "hall", "响" * 200)
    rendered = render_events(
        [local, adjacent],
        {"room": "房间", "hall": "大厅"},
        full_step=5,
        loud_from=frozenset({"hall"}),
    )
    lines = rendered.split("\n")
    assert "细" * 200 in lines[0]  # 最近拍本地点事件全文重放
    assert "响" * 80 + "…" in lines[1]  # 隔处动静不受 full_step 豁免，永远截断
    assert "响" * 81 not in lines[1]


def test_render_events_leaves_speech_untouched_by_loud_from() -> None:
    speech = WorldEvent(
        start=Minutes(0),
        end=None,
        step=1,
        kind="speech",
        owner_name="乙",
        intention="隔屋喊话。",
        result="隔屋喊话。",
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id="hall",
        influenced_names=["甲"],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=["甲", "乙"],
        nearby_names=[],
    )
    rendered = render_events([speech], {"hall": "大厅"}, loud_from=frozenset({"hall"}))
    assert "（隔处传来）" not in rendered  # 台词不跨场：渲染完全不动
    assert "对甲说：隔屋喊话。" in rendered


def test_action_events_carry_intervals_and_reject_inverted_ranges() -> None:
    span = WorldEvent(
        start=Minutes(10),
        end=Minutes(25),
        step=1,
        kind="action",
        owner_name="甲",
        intention="做事",
        result="做成了",
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id="room",
        influenced_names=[],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=["甲"],
        nearby_names=[],
    )
    assert (span.start, span.end) == (10, 25)  # 持续动作占一段世界时间
    instant = span.model_copy(update={"end": None})
    assert instant.end is None  # 瞬时事件（台词/环境/里程碑）区间为空
    with pytest.raises(ValidationError):
        _ = WorldEvent(
            start=Minutes(30),
            end=Minutes(20),
            step=1,
            kind="action",
            owner_name="甲",
            intention="做事",
            result="做成了",
            prose=None,
            effects=[],
            lines=[],
            speakers=[],
            location_id="room",
            influenced_names=[],
            visibility="public",
            propagation="normal",
            goal_node=None,
            present_names=["甲"],
            nearby_names=[],
        )


# ---------------------------------------------------------------------------
# 感知路由：邻接 loud 可见性矩阵（当事人/点名优先、private 恒不跨场、normal 不外传）
# ---------------------------------------------------------------------------


def test_event_visible_to_matrix_uses_frozen_audience() -> None:
    local = _event(1, "room", "甲", [], present=["乙"])
    boom = _event(2, "hall", "丙", [], present=[], nearby=["乙"])
    quiet = _event(3, "hall", "丙", [], present=["丙"])
    named = _event(4, "hall", "丙", ["乙"], present=["丙"])
    secret = _event(5, "hall", "丙", [], visibility="private", present=[], nearby=["乙"])
    same_room = _event(6, "room", "丙", [], present=["丙"])
    assert event_visible_to(local, "乙")
    assert event_visible_to(boom, "乙")
    assert not event_visible_to(quiet, "乙")
    assert event_visible_to(named, "乙")
    assert not event_visible_to(secret, "乙")
    assert not event_visible_to(same_room, "乙")


def test_perceive_reads_frozen_nearby_audience() -> None:
    log = EventLog()
    log.append(_event(1, "room", "甲", [], present=["乙"]))
    log.append(_event(2, "hall", "丙", [], present=[], nearby=["乙"]))
    log.append(_event(3, "hall", "丙", [], present=["丙"]))
    routed = log.perceive("乙")
    assert [e.step for e in routed] == [1, 2]


def test_scene_history_only_replays_local_outcome_and_audible_events() -> None:
    previous = _event(1, "room", "甲", []).model_copy(update={"kind": "narrative"})
    latest = previous.model_copy(update={"step": 2, "intention": "想出门", "result": "门锁着。"})
    rain = _event(3, "room", "甲", []).model_copy(update={"kind": "environment"})
    other = rain.model_copy(update={"location_id": "hall"})
    loud = other.model_copy(update={"propagation": "loud"})
    secret = loud.model_copy(update={"visibility": "private"})
    log = EventLog([previous, latest, rain, other, loud, secret])
    assert log.scene_history("room", frozenset({"hall"}), present_names=("甲",)) == [
        latest,
        rain,
        loud,
    ]
    assert log.scene_history("room", frozenset(), present_names=("甲",)) == [latest, rain]
    text = render_events([latest], {"room": "房间"})
    assert "门锁着。" in text
    assert "想出门" not in text
