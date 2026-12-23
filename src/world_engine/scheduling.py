"""节拍调度辅助：时间边界计算、到期定时器触发、世界触发器扫描与等待角色唤醒。

本模块包含从引擎拆分出的确定性调度逻辑，只依赖 WorldState、EventLog 与日志器，不调用模型；
等待唤醒与世界触发器匹配只根据事件自身的类别、地点与相关人物判断，不跨相邻地点触发。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from world_engine.events import WorldEvent, environment_event, event_visible_to
from world_engine.schemas import DepartSubject, MoveSubject, RemoveItem, SetAttribute, SpawnItem
from world_engine.state import Minutes

if TYPE_CHECKING:
    import logging
    from collections.abc import Sequence

    from world_engine.events import EventLog
    from world_engine.schemas import Propagation, WaitKind, WorldTrigger
    from world_engine.state import WorldState


def next_boundary(state: WorldState) -> Minutes:
    """计算全局下一个时间边界：取在场角色的 ``next_free`` 与所有定时器触发时刻中的最小值。"""
    candidates: list[int] = [c.next_free for c in state.characters.values() if c.is_present]
    candidates.extend(timer.at for timer in state.timers)
    return Minutes(min(candidates)) if candidates else state.clock


def has_runway(state: WorldState) -> bool:
    """世界是否仍有可推进的边界：至少有一名在场角色或一个未来定时器。"""
    return any(c.is_present for c in state.characters.values()) or bool(state.timers)


def has_ready_actor(state: WorldState) -> bool:
    """判断当前时间点是否有已到行动时间且未处于等待状态的在场角色。"""
    return any(
        c.is_present and c.next_free <= state.clock and c.waiting is None
        for c in state.characters.values()
    )


def has_due_timer(state: WorldState) -> bool:
    """判断当前时间点是否有已到触发时间的定时器。"""
    return any(timer.at <= state.clock for timer in state.timers)


def has_due_waiter(state: WorldState) -> bool:
    """判断是否有在场等待角色的截止时间已到（``clock >= until``）。"""
    return any(
        c.is_present and c.waiting is not None and c.waiting.until <= state.clock
        for c in state.characters.values()
    )


def wake_due_waiters(state: WorldState, rethink: set[str], log: logging.Logger) -> None:
    """在拍首唤醒所有已到截止时间的在场等待角色：清除等待状态、加入重想集合，使之在本拍即可行动。"""
    for character in state.characters.values():
        if not character.is_present:
            continue
        wait = character.waiting
        if wait is None or state.clock < wait.until:
            continue
        log.info("[引擎] 等待到期唤醒 name=%s until=%d", character.name, wait.until)
        character.waiting = None
        rethink.add(character.name)
        character.next_free = state.clock


def wake_matching_waiters(
    state: WorldState,
    rethink: set[str],
    events: Sequence[WorldEvent],
    log: logging.Logger,
) -> None:
    """在拍尾根据本拍新产生的事件匹配唤醒仍在等待的角色。

    被事件唤醒的角色会将 ``next_free`` 设为拍尾更新后的当前世界时间，在下一个时间边界参与行动；
    截止时间到期的唤醒已在拍首完成，此处不再重复检查。
    """
    for character in state.characters.values():
        if not character.is_present:
            continue
        wait = character.waiting
        if wait is None:
            continue
        if not any(
            _axis_matches(event, wait.kind, wait.location, wait.subject)
            and event_visible_to(
                event,
                character.name,
                character.location_id,
                viewer_neighbors=frozenset(state.locations[character.location_id].neighbors),
            )
            for event in events
        ):
            continue
        log.info("[引擎] 等待事件匹配唤醒 name=%s", character.name)
        character.waiting = None
        rethink.add(character.name)
        character.next_free = state.clock


def _axis_matches(
    event: WorldEvent, kind: WaitKind, location: str | None, subject: str | None
) -> bool:
    """按事件类别、地点与相关人物三个维度做确定性匹配，供角色等待唤醒与世界触发器共用。"""
    if kind == "action" and event.kind == "narrative":
        return location in (None, event.location_id) and any(
            isinstance(change, (MoveSubject, DepartSubject, SpawnItem, SetAttribute, RemoveItem))
            and (
                subject is None
                or change.actor == subject
                or (isinstance(change, (MoveSubject, DepartSubject)) and change.subject == subject)
            )
            for change in event.effects
        )
    if kind == "speech" and event.kind == "narrative":
        return (
            bool(event.speakers)
            and location in (None, event.location_id)
            and (subject is None or subject in event.speakers)
        )
    if kind not in ("any", event.kind):
        return False
    if location is not None and location != event.location_id:
        return False
    return subject is None or subject == event.owner_name or subject in event.influenced_names


def _audience(
    state: WorldState, location_id: str, propagation: Propagation
) -> tuple[list[str], list[str]]:
    """冻结事件发生时的直接在场观众与邻场听众名单。"""
    present = sorted(c.name for c in state.characters_at(location_id))
    nearby: list[str] = []
    if propagation == "loud":
        for location in state.locations.values():
            if location_id in location.neighbors:
                nearby.extend(c.name for c in state.characters_at(location.id))
    return present, sorted(nearby)


def fire_due_timers(
    state: WorldState, events: EventLog, label: int, log: logging.Logger
) -> list[WorldEvent]:
    """取出所有已到点的定时器并生成对应的环境事件，按 ``(触发时间, 入队顺序)`` 稳定排序。

    若目标地点已退场或在存档中不存在，则记录告警并丢弃该定时器。
    """
    indexed = [
        (index, timer) for index, timer in enumerate(state.timers) if timer.at <= state.clock
    ]
    indexed.sort(key=lambda pair: (pair[1].at, pair[0]))
    dropped = {index for index, _timer in indexed}
    state.timers = [timer for index, timer in enumerate(state.timers) if index not in dropped]
    fired: list[WorldEvent] = []
    for _index, timer in indexed:
        location = state.resolve_location(timer.location_id)
        if location is None:
            # 目标地点可能已退场或被手动改存档删掉，记录告警并跳过。
            log.warning(
                "[引擎] 到点定时器地点已不存在，丢弃 at=%d location=%s",
                timer.at,
                timer.location_id,
            )
            continue
        present_names, nearby_names = _audience(state, location.id, timer.propagation)
        event = environment_event(
            start=state.clock,
            step=label,
            text=timer.text,
            location_id=location.id,
            influenced_names=[],
            propagation=timer.propagation,
            present_names=present_names,
            nearby_names=nearby_names,
        )
        events.append(event)
        log.info("[引擎] 定时器落事件 at=%d location=%s\n%s", timer.at, location.id, timer.text)
        fired.append(event)
    return fired


def fire_world_triggers(
    state: WorldState,
    events: EventLog,
    new_events: Sequence[WorldEvent],
    label: int,
    log: logging.Logger,
) -> int:
    """扫描世界触发器：匹配本拍新事件后移出队列并生成一次性环境事件，返回本次触发的数量。"""
    if not state.world_triggers or not new_events:
        return 0
    fired: list[WorldTrigger] = []
    for trigger in state.world_triggers:
        if not any(
            _axis_matches(event, trigger.kind, trigger.location, trigger.subject)
            for event in new_events
            if event.visibility == "public"
        ):
            continue
        fired.append(trigger)
        log.info("[引擎] 世界触发器命中 beat=%d id=%s", label, trigger.id)
        location = state.resolve_location(trigger.location_id)
        if location is None:
            # 目标地点若已不存在，记录告警并同样移出触发器队列，避免残留无效触发器。
            log.warning(
                "[引擎] 世界触发器地点已不存在，丢弃 id=%s location=%s",
                trigger.id,
                trigger.location_id,
            )
            continue
        present_names, nearby_names = _audience(state, location.id, trigger.propagation)
        events.append(
            environment_event(
                start=state.clock,
                step=label,
                text=trigger.text,
                location_id=location.id,
                influenced_names=[],
                propagation=trigger.propagation,
                present_names=present_names,
                nearby_names=nearby_names,
            )
        )
    if fired:
        fired_ids = {t.id for t in fired}
        state.world_triggers = [t for t in state.world_triggers if t.id not in fired_ids]
    return len(fired)
