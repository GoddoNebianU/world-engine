"""结构化的世界状态：管理实体状态、经过校验的状态变更与世界时钟。

``apply_change`` 是接受或拒绝状态变更（无论来自裁决者、导演还是玩家）的唯一入口，
确保世界状态始终保持一致；被拒绝的变更不会产生任何副作用。
"""  # allow: SIZE_OK — 统一管理 12 种状态变更的准入与执行，集中在一处便于维护一致性。

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, NewType

from pydantic import BaseModel, ConfigDict, Field

from world_engine.schemas import (  # pydantic needs these at runtime for field building
    SCENE_DESCRIPTION_ATTRIBUTE,
    AddSubGoal,
    CharacterCard,
    DepartSubject,
    EntityChange,
    GoalChange,
    GoalTree,
    LocationCard,
    MainGoal,
    MoveSubject,
    Presence,
    RemoveItem,
    RetireCharacter,
    RetireLocation,
    ReturnSubject,
    RosterChange,
    ScheduleEvent,
    SetAttribute,
    SetMainline,
    SpawnCharacter,
    SpawnItem,
    SpawnLocation,
    StateChange,
    StoryBrief,
    StorytellerCard,
    SubGoal,
    TimerChange,
    UpdateGoal,
    WaitKind,
    WaitSpec,
    WorldLimits,
    WorldPolicies,
    WorldTimer,
    WorldTrigger,
    Worldview,
    valid_check,
)

if TYPE_CHECKING:
    from world_engine.config import WorldConfig

Minutes = NewType("Minutes", int)

_log = logging.getLogger("world_engine")

_REF_DECORATIONS = "「」『』“”‘’\"' \t"


def _plain_ref(ref: str) -> str:
    """去除名称两端的引号与空白字符，用于精确匹配未命中时的二次查找。"""
    return ref.strip(_REF_DECORATIONS)


def _goal_update_details(
    change: UpdateGoal, target: MainGoal | SubGoal, *, auto_closed: bool
) -> list[str]:
    """拼装目标更新的可读摘要：包含状态变化、文本修改、评语以及主线自动完成提示。"""
    details: list[str] = []
    if change.status is not None:
        details.append(f"{target.status}→{change.status}")
    if change.text is not None and isinstance(target, MainGoal):
        details.append(f"text「{change.text}」")
    if change.note is not None:
        details.append(f"note：{change.note}")
    if auto_closed:
        details.append("子目标全达成，主线自动了结")
    return details


_MINUTES_PER_DAY: int = 24 * 60

_MAX_TIMERS: Final[int] = 32  # 世界中同时存在的定时器数量上限

# 受保护角色的目标节点不允许进入这些终态。
_PROTECTED_BLOCKED_GOAL_STATUSES: Final[frozenset[str]] = frozenset({"failed", "suspended"})


class MemoryEntry(BaseModel):
    """绑定在特定世界时间点上的一条只读记忆记录。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    t: Minutes
    text: str = Field(min_length=1)
    source_ids: tuple[int, ...]


class StandingIntention(BaseModel):
    """角色当前延续中的行动打算：在完成、受阻或过期前可跨节拍沿用。

    ``horizon`` 是该打算的过期时刻（生成时刻加上预计持续分钟数）；到达该时刻后会触发重新思考。
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    targets: list[str]
    born: Minutes
    horizon: Minutes
    # 玩家手动注入的意图优先级高于模型判断，导演不会对其下发纠偏。
    from_player: bool

    def expired_at(self, now: Minutes) -> bool:
        """判断该行动打算在指定世界时间是否已过期。"""
        return now >= self.horizon


# 默认等待时长上限（分钟）：当角色未填写 until_offset 时使用的兜底等待时长。
_WAIT_DEADLINE: Final[int] = 240


class WaitingState(BaseModel):
    """处于等待状态的角色的运行时记录：记录唤醒条件与硬性截止时间。

    ``until`` 是绝对截止时刻（进入等待时的时钟加上 ``until_offset``，未填则默认加 240 分钟），
    确保即使一直没有匹配事件也能按时唤醒。``location`` 只能是当前地点 id 或 ``None``（不限地点）。
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    kind: WaitKind
    location: str | None
    subject: str | None
    until: Minutes


def absolutize_wait(
    spec: WaitSpec, *, clock: Minutes, location_id: str, log: logging.Logger
) -> WaitingState:
    """将角色声明的相对等待条件转换为带绝对截止时间的运行时等待状态。

    若 ``spec.location`` 非空且不是角色当前所在地点，会记录告警并改为不限地点，
    防止通过等待条件跨场景感知其他地点的动静。
    """
    location = spec.location
    if location is not None and location != location_id:
        log.warning("[引擎] 等待地点 %s 非所在地点 %s，按任何地方处理", location, location_id)
        location = None
    deadline = spec.until_offset if spec.until_offset is not None else _WAIT_DEADLINE
    return WaitingState(
        kind=spec.kind,
        location=location,
        subject=spec.subject,
        until=Minutes(clock + deadline),
    )


class CharacterState(BaseModel):
    """可变状态（MUTABLE_OK）：单个角色在运行期的实时状态。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    card: CharacterCard
    goal_tree: GoalTree
    goal_history: list[GoalTree]
    location_id: str
    next_free: Minutes
    attributes: dict[str, str]
    memories: list[MemoryEntry]
    standing: StandingIntention | None
    waiting: WaitingState | None
    # 导演下发的一次性纠偏提示，角色在下一次生成想法后即清空。
    directive: str | None
    retirable: bool
    # 剧本设定该角色的目标不可失败或搁置。
    goal_invincible: bool
    # 在场状态：away 表示暂时离场，location_id 仍保留最后合法地点。
    presence: Presence
    departed_at: Minutes | None
    last_location_id: str | None
    depart_note: str | None

    @property
    def name(self) -> str:
        """返回角色姓名。"""
        return self.card.name

    @property
    def is_present(self) -> bool:
        """角色当前是否在可模拟的场景中。"""
        return self.presence == "present"


class ItemState(BaseModel):
    """可变状态（MUTABLE_OK）：单件物品在运行期的所在位置、持有者与属性。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str
    location_id: str
    holder: str | None
    container: str | None
    attributes: dict[str, str]


class LocationState(BaseModel):
    """可变状态（MUTABLE_OK）：单个地点在运行期的实时状态，``description`` 可经准入更新。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str
    attributes: dict[str, str]
    # 单向听觉邻接：若 A.neighbors 包含 B，代表 B 处的大动静（loud 事件）能传到 A 处。
    neighbors: list[str]
    # 行走出口：若 A.exits 包含 B，代表角色可以从 A 直接移动到 B。
    exits: list[str]

    @classmethod
    def from_card(cls, card: LocationCard) -> LocationState:
        """根据地点设定卡生成运行期地点状态。"""
        return cls(
            id=card.id,
            name=card.name,
            description=card.description,
            attributes=dict(card.attributes),
            neighbors=[],
            exits=[],
        )


@dataclass(frozen=True, slots=True)
class Applied:
    """状态变更已通过校验并生效。"""

    summary: str


@dataclass(frozen=True, slots=True)
class Rejected:
    """状态变更被拒绝，``reason`` 说明拒绝原因。"""

    summary: str
    reason: str


type ChangeOutcome = Applied | Rejected


class WorldState(BaseModel):
    """可变状态（MUTABLE_OK）：完整、可持久化的世界状态快照。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    clock: Minutes = Minutes(0)
    day_start_minutes: int = Field(default=0, ge=0, lt=_MINUTES_PER_DAY)
    step: int = 0
    worldview: Worldview | None = None
    storyteller: StorytellerCard | None = None
    relations: dict[str, str] = Field(default_factory=dict)  # 角色名 → 一句话关系描述
    limits: WorldLimits = Field(default_factory=WorldLimits)
    policies: WorldPolicies = Field(default_factory=WorldPolicies)
    last_tension: int | None = Field(default=None, ge=0, le=100)
    locations: dict[str, LocationState] = Field(default_factory=dict)
    retired_locations: dict[str, LocationState] = Field(default_factory=dict)
    characters: dict[str, CharacterState] = Field(default_factory=dict)
    retired_characters: dict[str, CharacterState] = Field(default_factory=dict)
    items: dict[str, ItemState] = Field(default_factory=dict)
    timers: list[WorldTimer] = Field(default_factory=list)
    world_triggers: list[WorldTrigger] = Field(default_factory=list)
    story: StoryBrief | None = None

    def resolve_location(self, ref: str) -> LocationState | None:
        """按地点 id 或显示名称查找当前在用的地点。"""
        if ref in self.locations:
            return self.locations[ref]
        return next((loc for loc in self.locations.values() if loc.name == ref), None)

    def characters_at(self, location_id: str) -> list[CharacterState]:
        """返回当前在场且位于指定地点的所有角色；离场者不占据任何场景。"""
        return [
            c for c in self.characters.values() if c.is_present and c.location_id == location_id
        ]

    def items_at(self, location_id: str) -> list[ItemState]:
        """返回当前位于指定地点的物品；离场者携带的物品不可被原地拾取。"""
        present: list[ItemState] = []
        for item in self.items.values():
            if item.holder is not None:
                holder = self.characters.get(item.holder)
                if holder is None or not holder.is_present:
                    continue
                if holder.location_id != location_id:
                    continue
            if item.location_id == location_id:
                present.append(item)
        return present

    def format_clock(self) -> str:
        """结合配置的开局时间，将当前时钟格式化为 ``第N天 HH:MM``。"""
        total = self.day_start_minutes + self.clock
        day, within_day = divmod(total, _MINUTES_PER_DAY)
        hour, minute = divmod(within_day, 60)
        return f"第{day + 1}天 {hour:02d}:{minute:02d}"

    def apply_change(self, change: StateChange) -> ChangeOutcome:
        """校验并执行单条状态变更；若校验未通过则拒绝，且不修改任何现有状态。

        四类变更（实体、目标、名册、定时器）均遵循“先解析引用、再做准入校验、最后写入状态”的顺序，
        任何一步未通过都会直接返回 ``Rejected``。
        """
        match change:
            case SetAttribute() | MoveSubject() | SpawnItem() | RemoveItem():
                return self._apply_entity_change(change)
            case UpdateGoal() | AddSubGoal() | SetMainline():
                return self._apply_goal_change(change)
            case SpawnCharacter() | RetireCharacter() | SpawnLocation() | RetireLocation():
                return self._apply_roster_change(change)
            case DepartSubject() | ReturnSubject():
                return self._apply_presence_change(change)
            case ScheduleEvent():
                return self._apply_timer_change(change)

    def _apply_entity_change(self, change: EntityChange) -> ChangeOutcome:
        """处理实体相关变更：属性更新、位置移动、物品生成与物品销毁。"""
        match change:
            case SetAttribute(subject=subject, attribute=attribute, value=value):
                return self._set_attribute(subject, attribute, value)
            case MoveSubject(
                subject=subject, to_location=to_location, holder=holder, container=container
            ):
                return self._apply_move(subject, to_location, holder, container)
            case SpawnItem(
                name=name, location_id=location_id, holder=holder, attributes=attributes
            ):
                return self._apply_spawn_item(name, location_id, holder, attributes)
            case RemoveItem(subject=subject):
                return self._apply_remove_item(subject)
            case DepartSubject() | ReturnSubject():
                return self._apply_presence_change(change)

    def _apply_goal_change(self, change: GoalChange) -> ChangeOutcome:
        """处理目标相关变更：更新目标节点、新增子目标或切换新主线。"""
        match change:
            case UpdateGoal():
                return self._apply_update_goal(change)
            case AddSubGoal(subject=subject, sub=sub):
                return self._apply_add_subgoal(subject, sub)
            case SetMainline(subject=subject, main=main, subs=subs):
                return self._apply_set_mainline(subject, main, subs)

    def _apply_roster_change(self, change: RosterChange) -> ChangeOutcome:
        """处理名册与地图变更：角色与地点的入场及退场。"""
        match change:
            case SpawnCharacter(card=card, location=location, mainline=mainline, subs=subs):
                return self._apply_spawn_character(card, location, mainline, subs)
            case RetireCharacter(subject=subject):
                return self._apply_retire_character(subject)
            case SpawnLocation(card=card):
                return self._apply_spawn_location(card)
            case RetireLocation(subject=subject):
                return self._apply_retire_location(subject)

    def resolve_character(self, ref: str) -> CharacterState | None:
        """按名称查找角色：优先精确匹配，未命中则去除首尾引号空白后再查一次。"""
        return self.characters.get(ref) or self.characters.get(_plain_ref(ref))

    def resolve_item(self, ref: str) -> ItemState | None:
        """按名称查找物品：优先精确匹配，未命中则去除首尾引号空白后再查一次。"""
        return self.items.get(ref) or self.items.get(_plain_ref(ref))

    def resolve_location_ref(self, ref: str) -> LocationState | None:
        """按 id 或名称查找地点：优先精确匹配，未命中则去除首尾引号空白后再查一次。"""
        return self.resolve_location(ref) or self.resolve_location(_plain_ref(ref))

    def _set_attribute(self, subject: str, attribute: str, value: str) -> ChangeOutcome:
        """按“角色 → 物品 → 地点”的顺序查找目标对象并更新属性。

        若目标是地点且属性名为 ``description``，则直接更新地点的场景描述字段。
        """
        character = self.resolve_character(subject)
        if character is not None:
            character.attributes[attribute] = value
            return Applied(f"{subject}.{attribute}={value}")
        item = self.resolve_item(subject)
        if item is not None:
            item.attributes[attribute] = value
            return Applied(f"{subject}.{attribute}={value}")
        location = self.resolve_location_ref(subject)
        if location is None:
            return Rejected(f"set {subject}.{attribute}", f"未知对象：{subject}")
        if attribute == SCENE_DESCRIPTION_ATTRIBUTE:
            location.description = value
            return Applied(f"{location.id}.{SCENE_DESCRIPTION_ATTRIBUTE} 已改写场景描述")
        location.attributes[attribute] = value
        return Applied(f"{subject}.{attribute}={value}")

    def _apply_move(
        self, subject: str, to_location: str, holder: str | None, container: str | None
    ) -> ChangeOutcome:
        """移动角色或物品：先校验目标地点，再区分角色移动与物品移动（含持有者变更）。"""
        location = self.resolve_location_ref(to_location)
        if location is None:
            return Rejected(f"move {subject} to {to_location}", f"未知地点：{to_location}")
        character = self.resolve_character(subject)
        if character is not None:
            return self._move_character(character, location, holder, container)
        return self._move_item(subject, location, holder, container)

    def _move_character(
        self,
        character: CharacterState,
        location: LocationState,
        holder: str | None,
        container: str | None,
    ) -> ChangeOutcome:
        """按出口连通关系移动角色，拒绝时不得改动角色或随身物品位置。"""
        subject = character.name
        if holder is not None or container is not None:
            return Rejected(f"move {subject}", "角色不能被持有，holder 仅适用于物品")
        if not character.is_present:
            return Rejected(f"move {subject}", "角色已离场，不能移动")
        origin = self.locations.get(character.location_id)
        if origin is None:
            return Rejected(f"move {subject}", f"角色所在地点不存在：{character.location_id}")
        if origin.id == location.id:
            return Rejected(f"move {subject}", f"角色已在目标地点：{location.id}")
        if location.id not in origin.exits:
            return Rejected(
                f"move {subject}",
                f"地点不相邻：{origin.id} 无法直接到达 {location.id}",
            )
        character.location_id = location.id
        for item in self.items.values():
            if item.holder == character.name:
                item.location_id = location.id
        return Applied(f"{subject} -> {location.id}")

    def _move_item(
        self, subject: str, location: LocationState, holder: str | None, container: str | None
    ) -> ChangeOutcome:
        """验证容器关系后一起移动内容物。"""
        item = self.resolve_item(subject)
        if item is None:
            return Rejected(f"move {subject}", f"未知对象：{subject}")
        if item.holder is not None:
            holder_character = self.characters.get(item.holder)
            if holder_character is not None and not holder_character.is_present:
                return Rejected(f"move {subject}", f"物品由离场者 {item.holder} 携带")
        if container is not None:
            parent = self.items.get(container)
            if holder is not None or not parent or parent.location_id != location.id:
                return Rejected(f"move {subject}", "容器必须在目标地点且不能同时指定持有人")
            if item.name in self.container_chain(parent.name):
                return Rejected(f"move {subject}", "不能循环装载")
            holder = parent.holder
        result = self._place_item(item, location, holder)
        if isinstance(result, Applied):
            item.container = container
            for other in self.items.values():
                if item.name in self.container_chain(other.name):
                    other.holder = item.holder
                    other.location_id = item.location_id
        return result

    def container_chain(self, name: str) -> set[str]:
        """返回物品及其各层容器，非法引用和循环在读档时拒绝。"""
        chain: set[str] = set()
        current: str | None = name
        while current is not None:
            if current in chain or current not in self.items:
                msg = f"物品 {name} 的容器引用无效：{current}"
                raise ValueError(msg)
            chain.add(current)
            current = self.items[current].container
        return chain

    def _apply_spawn_item(
        self,
        name: str,
        location_id: str,
        holder: str | None,
        attributes: dict[str, str],
    ) -> ChangeOutcome:
        """生成新物品：依次校验重名与数量上限、目标地点以及持有者。"""
        admission = self._spawn_item_admission_rejection(name)
        if admission is not None:
            return admission
        location = self.resolve_location(location_id)
        if location is None:
            return Rejected(f"spawn_item {name} at {location_id}", f"未知地点：{location_id}")
        item = ItemState(
            name=name,
            location_id=location.id,
            holder=holder,
            container=None,
            attributes=attributes,
        )
        outcome = self._place_item(item, location, holder)
        if isinstance(outcome, Rejected):
            return outcome
        self.items[name] = item
        return Applied(f"spawn_item {name} @ {location.id}")

    def _spawn_item_admission_rejection(self, name: str) -> Rejected | None:
        """检查新物品是否与现有角色或物品重名，以及是否超出物品数量上限。"""
        if name in self.items or name in self.characters:
            return Rejected(f"spawn_item {name}", "同名对象已存在")
        if self.limits.max_items is not None and len(self.items) >= self.limits.max_items:
            return Rejected(f"spawn_item {name}", f"物品数已达上限 {self.limits.max_items}")
        return None

    def _apply_remove_item(self, subject: str) -> ChangeOutcome:
        """移除指定物品：支持精确匹配或去除引号空白后的二次匹配。"""
        name = subject if subject in self.items else _plain_ref(subject)
        if name not in self.items:
            return Rejected(f"remove_item {subject}", f"未知物品：{subject}")
        item = self.items[name]
        if item.holder is not None:
            holder_character = self.characters.get(item.holder)
            if holder_character is not None and not holder_character.is_present:
                return Rejected(f"remove_item {subject}", f"物品由离场者 {item.holder} 携带")
        if any(other.container == name for other in self.items.values()):
            return Rejected(name, "移除前请先取出容器中的物品")
        _ = self.items.pop(name)
        return Applied(f"remove_item {name}")

    def _place_item(
        self, item: ItemState, location: LocationState, holder: str | None
    ) -> ChangeOutcome:
        """放置物品：若指定了持有者，先校验持有者角色是否存在，再更新物品位置与持有关系。"""
        if holder is None:
            item.location_id = location.id
            item.holder = None
            return Applied(f"{item.name} -> {location.id}")
        holder_character = self.resolve_character(holder)
        if holder_character is None:
            return Rejected(f"move {item.name} to {holder}", f"未知持有者：{holder}")
        if not holder_character.is_present:
            return Rejected(f"move {item.name} to {holder}", f"持有者已离场：{holder}")
        if holder_character.location_id != location.id:
            return Rejected(
                f"move {item.name} to {holder}",
                f"持有者 {holder} 不在目标地点 {location.id}",
            )
        item.holder = holder_character.name
        item.location_id = location.id
        return Applied(f"{item.name} -> {holder} 手中")

    def _apply_update_goal(self, change: UpdateGoal) -> ChangeOutcome:
        """更新目标节点：解析角色与目标节点后生成新目标树，并在所有子目标达成时自动完成主线。"""
        resolved = self._resolve_goal_node(change.subject, change.node)
        if isinstance(resolved, Rejected):
            return resolved
        character, target = resolved
        if character.goal_invincible and change.status in _PROTECTED_BLOCKED_GOAL_STATUSES:
            return Rejected(
                f"{change.subject}.goal[{change.node}]",
                "剧本设定该角色的目标不可失败或搁置",
            )
        tree = character.goal_tree
        update: dict[str, object] = {}
        if change.status is not None:
            update["status"] = change.status
        if change.note is not None:
            update["note"] = change.note
        if change.text is not None and isinstance(target, MainGoal):
            update["text"] = change.text
        if change.node == "main":
            new_tree = tree.model_copy(update={"main": tree.main.model_copy(update=update)})
        else:
            new_subs = [
                sub.model_copy(update=update) if sub.id == change.node else sub for sub in tree.subs
            ]
            new_tree = tree.model_copy(update={"subs": new_subs})
        auto_closed = self._should_auto_close(new_tree)
        if auto_closed:
            new_main = new_tree.main.model_copy(update={"status": "completed"})
            new_tree = new_tree.model_copy(update={"main": new_main})
        character.goal_tree = new_tree
        details = _goal_update_details(change, target, auto_closed=auto_closed)
        return Applied(f"{change.subject}.goal[{change.node}] " + "；".join(details or ["已更新"]))

    def _resolve_goal_node(
        self, subject: str, node: str
    ) -> tuple[CharacterState, MainGoal | SubGoal] | Rejected:
        """查找目标所属的角色与对应节点，均存在时才返回。"""
        character = self.characters.get(subject)
        if character is None:
            return Rejected(f"update_goal {subject}.{node}", f"未知角色：{subject}")
        target = character.goal_tree.find(node)
        if target is None:
            return Rejected(f"update_goal {subject}.{node}", f"未知目标节点：{node}")
        return character, target

    @staticmethod
    def _should_auto_close(tree: GoalTree) -> bool:
        """判断主线是否应自动完成：开启了自动完成开关、主线仍在进行中，且存在子目标并已全部达成。

        若子目标中含有失败或搁置状态，则不会自动算作主线达成，而是留给导演评估处理。
        """
        return (
            tree.main.close_on_subgoals
            and tree.main.status == "active"
            and tree.all_subs_completed()
        )

    def _apply_add_subgoal(self, subject: str, sub: SubGoal) -> ChangeOutcome:
        """新增子目标：校验角色与子目标 id、前置依赖合法后，将其追加到当前目标树。"""
        character = self.characters.get(subject)
        if character is None:
            return Rejected(f"add_subgoal {subject}", f"未知角色：{subject}")
        if character.goal_invincible and sub.status in _PROTECTED_BLOCKED_GOAL_STATUSES:
            return Rejected(
                f"add_subgoal {subject}.{sub.id}",
                "剧本设定该角色的目标不可失败或搁置",
            )
        admission = self._subgoal_admission_rejection(subject, character.goal_tree, sub)
        if admission is not None:
            return admission
        tree = character.goal_tree
        character.goal_tree = tree.model_copy(update={"subs": [*tree.subs, sub]})
        return Applied(f"{subject}.goal[{sub.id}] 已立项：{sub.text}")

    def _check_targets(self, owner: str, subs: list[SubGoal]) -> bool:
        """立项时拒绝可能永远无法观察的验收条件。"""
        return all(
            valid_check(
                step.check,
                owner,
                set(self.characters) | {owner},
                set(self.locations),
                set(self.items),
            )
            for step in subs
        )

    def _subgoal_admission_rejection(
        self, subject: str, tree: GoalTree, sub: SubGoal
    ) -> Rejected | None:
        """检查新增子目标的 id 是否重复，以及声明的前置依赖是否都存在于当前目标树中。"""
        if not self._check_targets(subject, [sub]):
            return Rejected(subject, "子目标验收条件引用无效")
        if tree.find(sub.id) is not None:
            return Rejected(f"add_subgoal {subject}.{sub.id}", f"子目标 id 已存在：{sub.id}")
        dangling = [req for req in sub.requires if req not in {s.id for s in tree.subs}]
        if dangling:
            return Rejected(f"add_subgoal {subject}.{sub.id}", f"依赖不存在的子目标：{dangling}")
        return None

    def _apply_set_mainline(
        self, subject: str, main: MainGoal, subs: list[SubGoal]
    ) -> ChangeOutcome:
        """切换新主线：校验角色与新目标树合法后，将原目标树存入历史记录并替换为新目标树。"""
        character = self.characters.get(subject)
        if character is None:
            return Rejected(f"set_mainline {subject}", f"未知角色：{subject}")
        if character.goal_invincible:
            if character.goal_tree.main.status == "active":
                return Rejected(
                    f"set_mainline {subject}",
                    "剧本设定该角色的目标不可失败或搁置；进行中的主线不能替换",
                )
            blocked = main.status in _PROTECTED_BLOCKED_GOAL_STATUSES or any(
                sub.status in _PROTECTED_BLOCKED_GOAL_STATUSES for sub in subs
            )
            if blocked:
                return Rejected(
                    f"set_mainline {subject}",
                    "剧本设定该角色的目标不可失败或搁置；新目标不能以失败或搁置状态开始",
                )
        if not self._check_targets(subject, subs):
            return Rejected(subject, "子目标验收条件引用无效")
        try:
            new_tree = GoalTree(main=main, subs=subs)
        except ValueError as err:
            return Rejected(f"set_mainline {subject}", str(err))
        character.goal_history = [*character.goal_history, character.goal_tree]
        character.goal_tree = new_tree
        return Applied(f"{subject} 新主线「{main.text}」")

    def _apply_spawn_character(
        self, card: CharacterCard, location: str, mainline: str, subs: list[SubGoal]
    ) -> ChangeOutcome:
        """新角色入场：校验重名与数量上限、初始地点及目标树后，将角色加入世界。"""
        admission = self._spawn_character_admission_rejection(card)
        if admission is not None:
            return admission
        target = self.resolve_location(location)
        if target is None:
            return Rejected(f"spawn_character {card.name} at {location}", f"未知地点：{location}")
        if not self._check_targets(card.name, subs):
            return Rejected(card.name, "子目标验收条件引用无效")
        try:
            tree = GoalTree(main=MainGoal(text=mainline), subs=subs)
        except ValueError as err:
            return Rejected(f"spawn_character {card.name}", str(err))
        self.characters[card.name] = CharacterState(
            card=card,
            goal_tree=tree,
            goal_history=[],
            location_id=target.id,
            next_free=self.clock,
            attributes={},
            memories=[],
            standing=None,
            waiting=None,
            directive=None,
            # 运行期动态加入的角色默认允许退场。
            retirable=True,
            goal_invincible=False,
            presence="present",
            departed_at=None,
            last_location_id=None,
            depart_note=None,
        )
        return Applied(f"spawn_character {card.name} @ {target.id}")

    def _spawn_character_admission_rejection(self, card: CharacterCard) -> Rejected | None:
        """检查新角色是否与在场角色、已退场角色或物品重名，以及是否超出角色数量上限。"""
        if card.name in self.characters:
            return Rejected(f"spawn_character {card.name}", "同名角色已存在")
        if card.name in self.retired_characters:
            return Rejected(f"spawn_character {card.name}", "角色名已被退役角色占用")
        if card.name in self.items:
            return Rejected(f"spawn_character {card.name}", "同名物品已存在")
        if self.limits.max_characters is not None and len(self.characters) >= (
            self.limits.max_characters
        ):
            reason = f"角色数已达上限 {self.limits.max_characters}"
            return Rejected(f"spawn_character {card.name}", reason)
        return None

    def _apply_presence_change(self, change: DepartSubject | ReturnSubject) -> ChangeOutcome:
        """处理暂时离场与受控回场：离场保留档案和最后地点，回场校验已登记地点。"""
        character = self.resolve_character(change.subject)
        if character is None:
            return Rejected(f"{change.kind} {change.subject}", f"未知角色：{change.subject}")
        if isinstance(change, DepartSubject):
            if not character.is_present:
                return Rejected(f"depart {character.name}", "角色已离场")
            character.presence = "away"
            character.departed_at = self.clock
            character.last_location_id = character.location_id
            character.depart_note = change.destination_note
            character.standing = None
            character.waiting = None
            character.directive = None
            return Applied(f"depart {character.name} @ {character.last_location_id}")
        if character.is_present:
            return Rejected(f"return {character.name}", "角色仍在场")
        location = self.resolve_location_ref(change.location_id)
        if location is None:
            return Rejected(
                f"return {character.name} to {change.location_id}",
                f"未知地点：{change.location_id}",
            )
        character.presence = "present"
        character.location_id = location.id
        character.last_location_id = location.id
        character.departed_at = None
        character.depart_note = None
        character.standing = None
        character.waiting = None
        character.directive = None
        character.next_free = max(character.next_free, self.clock)
        for item in self.items.values():
            if item.holder == character.name:
                item.location_id = location.id
        return Applied(f"return {character.name} @ {location.id}")

    def _apply_retire_character(self, subject: str) -> ChangeOutcome:
        """角色退场：确认允许退场且主线已结束后，放下随身物品、清理关系条目并移入归档。"""
        character = self.characters.get(subject)
        if character is None:
            return Rejected(f"retire_character {subject}", f"未知角色：{subject}")
        if character.is_present:
            return self._apply_retire_character_present(character)
        return self._apply_retire_character_away(character)

    def _apply_retire_character_present(self, character: CharacterState) -> ChangeOutcome:
        """处理在场角色的永久退场。"""
        subject = character.name
        if not character.retirable:
            return Rejected(f"retire_character {subject}", "剧本设定该角色不可退场")
        if len(self.characters) == 1:
            return Rejected(f"retire_character {subject}", "不能退场最后一名角色")
        if character.goal_tree.main.status == "active":
            return Rejected(f"retire_character {subject}", "主线仍在进行，须先由导演了结或挂起")
        for item in self.items.values():
            if item.holder == subject:
                item.holder = None
        _ = self.relations.pop(subject, None)
        _ = self.characters.pop(subject)
        self.retired_characters[subject] = character
        return Applied(f"retire_character {subject}")

    def _apply_retire_character_away(self, character: CharacterState) -> ChangeOutcome:
        """处理离场角色的永久退场，其携带物品留在最后地点。"""
        subject = character.name
        if not character.retirable:
            return Rejected(f"retire_character {subject}", "剧本设定该角色不可退场")
        if len(self.characters) == 1:
            return Rejected(f"retire_character {subject}", "不能退场最后一名角色")
        if character.goal_tree.main.status == "active":
            return Rejected(f"retire_character {subject}", "主线仍在进行，须先由导演了结或挂起")
        for item in self.items.values():
            if item.holder == subject:
                item.holder = None
                item.location_id = character.location_id
        _ = self.relations.pop(subject, None)
        _ = self.characters.pop(subject)
        self.retired_characters[subject] = character
        return Applied(f"retire_character {subject}")

    def _apply_spawn_location(self, card: LocationCard) -> ChangeOutcome:
        """开辟新地点：校验 id 未重复且未超地点上限后加入世界。"""
        admission = self._spawn_location_admission_rejection(card)
        if admission is not None:
            return admission
        self.locations[card.id] = LocationState.from_card(card)
        return Applied(f"spawn_location {card.id}")

    def _spawn_location_admission_rejection(self, card: LocationCard) -> Rejected | None:
        """检查新地点 id 是否与现有或已归档地点重复，以及是否超出地点数量上限。"""
        if card.id in self.locations or card.id in self.retired_locations:
            return Rejected(f"spawn_location {card.id}", "地点 id 已存在")
        if self.limits.max_locations is not None and len(self.locations) >= (
            self.limits.max_locations
        ):
            return Rejected(
                f"spawn_location {card.id}", f"地点数已达上限 {self.limits.max_locations}"
            )
        return None

    def _apply_retire_location(self, subject: str) -> ChangeOutcome:
        """关闭地点：确认地点内无角色和物品后，移除绑定在该地点的触发器并将地点归档。"""
        location = self.locations.get(subject)
        if location is None:
            return Rejected(f"retire_location {subject}", f"未知地点：{subject}")
        admission = self._retire_location_admission_rejection(subject)
        if admission is not None:
            return admission
        aimed = [trigger for trigger in self.world_triggers if trigger.location_id == subject]
        if aimed:
            ids = "、".join(trigger.id for trigger in aimed)
            _log.warning("[引擎] 世界触发器随地点退场丢弃 id=%s location=%s", ids, subject)
            self.world_triggers = [t for t in self.world_triggers if t.location_id != subject]
        _ = self.locations.pop(subject)
        self.retired_locations[subject] = location
        return Applied(f"retire_location {subject}")

    def _retire_location_admission_rejection(self, subject: str) -> Rejected | None:
        """检查待关闭地点是否已清空角色和物品，并确保不会关闭世界中的最后一个地点。"""
        if self.characters_at(subject):
            return Rejected(f"retire_location {subject}", "地点仍有角色在场")
        if self.items_at(subject):
            return Rejected(f"retire_location {subject}", "地点仍有物品在场")
        if any(
            not character.is_present and character.location_id == subject
            for character in self.characters.values()
        ):
            return Rejected(f"retire_location {subject}", "地点仍是离场角色的最后所在地")
        if len(self.locations) == 1:
            return Rejected(f"retire_location {subject}", "不能退场最后一个地点")
        return None

    def _apply_timer_change(self, change: TimerChange) -> ChangeOutcome:
        """预约定时器：校验触发时间、数量上限与目标地点后加入定时器列表。"""
        admission = self._timer_admission_rejection(change)
        if admission is not None:
            return admission
        location = self.resolve_location(change.location_id)
        if location is None:
            return Rejected(
                f"schedule_event {change.location_id} @ {change.at}",
                f"未知地点：{change.location_id}",
            )
        self.timers.append(
            WorldTimer(
                at=change.at,
                text=change.text,
                location_id=location.id,
                propagation=change.propagation,
            )
        )
        return Applied(f"schedule_event {location.id} @ {change.at}")

    def _timer_admission_rejection(self, change: TimerChange) -> Rejected | None:
        """检查定时器的触发时刻是否在当前时钟之后，且定时器总数未超过上限。"""
        summary = f"schedule_event {change.location_id} @ {change.at}"
        if change.at <= self.clock:
            return Rejected(summary, "定时时刻已过")
        if len(self.timers) >= _MAX_TIMERS:
            return Rejected(summary, "定时器超上限")
        return None


def initial_state(config: WorldConfig) -> WorldState:
    """根据加载完成的世界配置构建初始的世界状态快照。"""
    story = config.story
    return WorldState(
        clock=Minutes(0),
        day_start_minutes=config.start_minutes(),
        worldview=config.worldview,
        storyteller=config.storyteller,
        relations=dict(config.relations),
        story=StoryBrief(arc=story.arc, casting=dict(story.casting)),
        world_triggers=list(story.triggers),
        timers=list(story.timers),
        limits=config.limits,
        policies=config.policies,
        locations={
            spec.card.id: LocationState(
                id=spec.card.id,
                name=spec.card.name,
                description=spec.card.description,
                attributes=dict(spec.card.attributes),
                neighbors=list(spec.neighbors),
                exits=list(spec.exits),
            )
            for spec in config.locations
        },
        characters={
            spec.card.name: CharacterState(
                card=spec.card,
                goal_tree=spec.goal_tree,
                goal_history=[],
                location_id=spec.location_id,
                next_free=Minutes(0),
                attributes={},
                # 将角色设定中的过往经历作为初始记忆写入（时间戳为 0），与运行期新增记忆统一管理。
                memories=[
                    MemoryEntry(t=Minutes(0), text=text, source_ids=())
                    for text in spec.card.memories
                ],
                standing=None,
                waiting=None,
                directive=None,
                retirable=spec.retirable,
                goal_invincible=spec.goal_invincible,
                presence="present",
                departed_at=None,
                last_location_id=None,
                depart_note=None,
            )
            for spec in config.characters
        },
        items={
            spec.name: ItemState(
                name=spec.name,
                location_id=spec.location_id,
                holder=spec.holder,
                container=None,
                attributes=spec.attributes,
            )
            for spec in config.items
        },
    )
