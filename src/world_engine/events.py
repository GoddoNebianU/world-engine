"""只追加的世界事件日志与按角色过滤的感知机制。

事件一经写入即不可修改；磁盘上的 JSONL 事件文件记录了整局模拟发生过的全部事实。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from world_engine.schemas import (  # pydantic needs this at runtime for field building
    GOAL_STATUS_LABELS,
    Propagation,
    Speech,
    StateChange,
    Visibility,
)
from world_engine.state import (  # noqa: TC001  # pydantic needs this at runtime for field building
    CharacterState,
    Minutes,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

type EventKind = Literal["action", "environment", "speech", "goal", "narrative"]

# 从相邻地点传来的大动静在渲染时固定截断字数，只保留简短梗概。
_LOUD_CLIP: Final[int] = 80


class WorldEvent(BaseModel):
    """记录单条既成事实的不可变事件对象。

    ``start`` 表示事件发生的时刻；``end`` 为空代表瞬时事件（如台词、环境动静、目标里程碑），
    非空则代表持续性事件跨越的时间区间。
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    start: Minutes
    end: Minutes | None = None
    step: int
    kind: EventKind
    owner_name: str | None
    intention: str
    result: str
    prose: str | None = None
    effects: list[StateChange] = Field(default_factory=list)
    lines: list[Speech] = Field(default_factory=list)
    speakers: list[str] = Field(default_factory=list)
    location_id: str
    influenced_names: list[str] = Field(default_factory=list)
    visibility: Visibility = "public"
    propagation: Propagation = "normal"  # 传播范围：loud 表示动静很大，相邻地点也能听见
    goal_node: str | None = None  # 仅用于 kind="goal"：记录 main 或子目标 ID
    # 事件发生当时冻结的观众：None 代表旧存档事件，走地点兼容逻辑；空列表代表当时确实无人。
    present_names: list[str] | None = None
    nearby_names: list[str] | None = None

    @model_validator(mode="after")
    def _check_interval(self) -> WorldEvent:
        if self.end is not None and self.end < self.start:
            msg = f"事件区间非法：end({self.end}) < start({self.start})"
            raise ValueError(msg)
        return self


def environment_event(  # noqa: PLR0913 — 环境事件工厂函数，按字段逐一具名传入
    *,
    start: Minutes,
    step: int,
    text: str,
    location_id: str,
    influenced_names: list[str],
    propagation: Propagation = "normal",
    present_names: list[str] | None = None,
    nearby_names: list[str] | None = None,
) -> WorldEvent:
    """构造一条世界环境事件（用于到期定时器与条件触发器）。"""
    return WorldEvent(
        start=start,
        step=step,
        kind="environment",
        owner_name=None,
        intention=text,
        result=text,
        location_id=location_id,
        influenced_names=influenced_names,
        propagation=propagation,
        present_names=present_names,
        nearby_names=nearby_names,
    )


def goal_milestone_event(
    t: Minutes, step: int, character: CharacterState, *, node: str, summary: str
) -> WorldEvent:
    """构造一条仅角色本人可见的目标里程碑事件。"""
    return WorldEvent(
        start=t,
        step=step,
        kind="goal",
        owner_name=character.name,
        intention=summary,
        result=summary,
        location_id=character.location_id,
        goal_node=node,
        visibility="private",
    )


def retire_milestone_event(
    t: Minutes, step: int, character: CharacterState, *, witnesses: Sequence[str]
) -> WorldEvent:
    """构造角色退场时的主线归档事件，并通知同场景的其他在场角色。"""
    label = GOAL_STATUS_LABELS[character.goal_tree.main.status]
    summary = f"{character.name} 退场：主线「{character.goal_tree.main.text}」{label}，随退场归档"
    return WorldEvent(
        start=t,
        step=step,
        kind="goal",
        owner_name=character.name,
        intention=summary,
        result=summary,
        location_id=character.location_id,
        goal_node="main",
        visibility="private",
        influenced_names=sorted(witnesses),
    )


class EventLog:
    """内存中的事件流容器（MUTABLE_OK），负责维护事件列表并增量追加写入 JSONL 文件。"""

    def __init__(self, events: Iterable[WorldEvent] = ()) -> None:
        """使用已持久化的初始事件序列创建事件日志。"""
        self._events: list[WorldEvent] = list(events)
        self._flushed: int = len(self._events)

    def __len__(self) -> int:
        """返回当前记录的事件总数。"""
        return len(self._events)

    def __iter__(self) -> Iterator[WorldEvent]:
        """按发生先后顺序遍历所有事件。"""
        return iter(self._events)

    def append(self, event: WorldEvent) -> None:
        """追加一条新事件。"""
        self._events.append(event)

    def since(self, offset: int) -> list[WorldEvent]:
        """返回从指定偏移起追加的事件，不复制此前的整段历史。"""
        return self._events[offset:]

    def recent(self, limit: int = 50) -> list[WorldEvent]:
        """返回最近发生的 ``limit`` 条事件（不限地点）。"""
        return self._events[-limit:]

    def scene_history(
        self,
        scene_id: str,
        neighbors: frozenset[str],
        present_names: Sequence[str] | None = None,
    ) -> list[WorldEvent]:
        """取上次本场叙事、到达等动作以及其后可听见的环境事件。

        传入 ``present_names`` 时，带冻结观众名单的新事件只在本场当前全体角色
        当时都能感知时才进入历史，避免新来者回看旧对话。
        """
        history: list[WorldEvent] = []
        audience = frozenset(present_names) if present_names is not None else None
        for event in reversed(self._events):
            if event.visibility != "public":
                continue
            explicit = event.present_names is not None or event.nearby_names is not None
            if explicit and audience is not None:
                seen = set(event.present_names or [])
                if event.propagation == "loud":
                    seen.update(event.nearby_names or [])
                if not audience or not audience <= seen:
                    continue
            local = event.location_id == scene_id
            if local and event.kind == "narrative":
                history.append(event)
                break
            if local and event.kind == "action":
                history.append(event)
                continue
            if event.kind == "environment" and (
                local or (event.location_id in neighbors and event.propagation == "loud")
            ):
                history.append(event)
        return history[::-1]

    def perceive(
        self,
        viewer_name: str,
        viewer_location_id: str,
        limit: int = 30,
        *,
        viewer_neighbors: frozenset[str] = frozenset(),
    ) -> list[WorldEvent]:
        """筛选指定角色能够感知到的最近事件（包括本人参与、同场景公开或相邻地点传来的大动静）。"""
        visible = [
            event
            for event in self._events
            if event_visible_to(
                event, viewer_name, viewer_location_id, viewer_neighbors=viewer_neighbors
            )
        ]
        return visible[-limit:]

    def unflushed(self) -> list[WorldEvent]:
        """返回尚未写入磁盘的新增事件列表。"""
        return self._events[self._flushed :]

    def mark_flushed(self) -> None:
        """将当前所有事件标记为已写入磁盘。"""
        self._flushed = len(self._events)

    def flush(self, path: Path) -> int:
        """将尚未持久化的事件追加写入 JSONL 文件，返回本次写入的行数。"""
        pending = self.unflushed()
        if pending:
            with path.open("a", encoding="utf-8") as stream:
                for event in pending:
                    _ = stream.write(event.model_dump_json() + "\n")
            self.mark_flushed()
        return len(pending)

    @classmethod
    def load(cls, path: Path) -> EventLog:
        """从磁盘上的 JSONL 文件完整加载事件日志。"""
        events = [
            WorldEvent.model_validate_json(line)
            for line in path.read_text("utf-8").splitlines()
            if line
        ]
        return cls(events)


def event_visible_to(
    event: WorldEvent,
    viewer_name: str,
    viewer_location_id: str,
    *,
    viewer_neighbors: frozenset[str] = frozenset(),
) -> bool:
    """判断指定角色是否能够感知到该事件。

    事件发起人与被点名的受影响角色始终可见；私密事件对其他所有人不可见。
    新事件在发生时冻结了直接在场与邻场听众名单，只有名单内的人可见；
    旧存档事件缺少名单字段时才按当前地点与邻接 ``loud`` 兼容判断。
    """
    if viewer_name == event.owner_name or viewer_name in event.influenced_names:
        return True
    if event.visibility == "private":
        return False
    if event.present_names is not None or event.nearby_names is not None:
        if event.present_names is not None and viewer_name in event.present_names:
            return True
        return event.nearby_names is not None and viewer_name in event.nearby_names
    if event.location_id == viewer_location_id:
        return True
    return event.propagation == "loud" and event.location_id in viewer_neighbors


def render_events(  # noqa: PLR0913 — 事件渲染需要保留各可选展示参数
    events: Sequence[WorldEvent],
    location_names: dict[str, str],
    *,
    clip: int | None = None,
    full_step: int | None = None,
    loud_from: frozenset[str] = frozenset(),
    viewer_name: str | None = None,
) -> str:
    """将事件列表渲染为紧凑的提示词文本。

    ``full_step`` 及其之后的回合保留完整内容，更早的回合按 ``clip`` 长度截断；
    从相邻地点（``loud_from``）传来的非对话事件统一加上「（隔处传来）」前缀并截断。
    """

    def trim(text: str, event: WorldEvent, *, loud: bool) -> str:
        if loud:
            return text if len(text) <= _LOUD_CLIP else text[:_LOUD_CLIP] + "…"
        if full_step is not None and event.step >= full_step:
            return text
        if clip is None or len(text) <= clip:
            return text
        return text[:clip] + "…"

    lines: list[str] = []
    for event in events:
        owner = event.owner_name if event.owner_name is not None else "（世界）"
        place = location_names.get(event.location_id, event.location_id)
        head = f"[回合{event.step}｜{place}] {owner}"
        heard_from_afar = (
            viewer_name is not None
            and event.nearby_names is not None
            and viewer_name in event.nearby_names
            and (event.present_names is None or viewer_name not in event.present_names)
        )
        loud = event.kind != "speech" and (event.location_id in loud_from or heard_from_afar)
        if event.kind == "speech":
            to = "、".join(event.influenced_names)
            detail = (
                f"对{to}说：{trim(event.result, event, loud=loud)}"
                if to
                else f"开口说：{trim(event.result, event, loud=loud)}"
            )
        elif event.kind == "narrative":
            # 记忆与目标判定依据已发生的结果。
            detail = trim(event.result, event, loud=loud)
        else:
            intention = trim(event.intention, event, loud=loud)
            result = trim(event.result, event, loud=loud)
            detail = intention if event.intention == event.result else f"{intention} → {result}"
        prefix = "（隔处传来）" if loud else ""
        lines.append(f"{head}：{prefix}{detail}")
    return "\n".join(lines)
