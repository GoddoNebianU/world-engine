"""世界配置加载模块：读取单个剧本 JSON 文件，解析并校验为强类型配置对象。

JSON 解析、地点/角色引用校验与剧情节拍换算均集中在本模块。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast, override

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from world_engine.schemas import (  # pydantic needs this at runtime for field building
    CharacterCard,
    GoalStep,
    GoalTree,
    LocationCard,
    MainGoal,
    Propagation,
    StoryPlan,
    StorytellerCard,
    SubGoal,
    WaitKind,
    WorldLimits,
    WorldPolicies,
    WorldTimer,
    WorldTrigger,
    Worldview,
    valid_check,
)

if TYPE_CHECKING:
    from pathlib import Path


class LLMSettings(BaseModel):
    """OpenAI 兼容服务的端点、模型与推理档位配置。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    # 默认对接 OpenAI；端点、模型与档位均可通过环境变量或 CLI 覆盖。
    model: str = "gpt-4o-mini"
    light_model: str | None = None
    reasoning_effort: str | None = None
    base_url: str = "https://api.openai.com/v1"


class MemorySettings(BaseModel):
    """角色记忆容量上限与压缩保留条数配置。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    cap: int = Field(ge=2)
    condense_keep: int = Field(ge=0)


class DirectorSettings(BaseModel):
    """导演评估频率与触发实质判定的张力阈值配置。

    导演同时负责检查角色意图是否偏离目标，因此默认每回合评估一次；调大 ``every`` 可减少调用次数，
    但目标判定与意图纠偏也会相应延后。
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    every: int = Field(ge=1)
    act_above: int = Field(ge=0, le=100)


class DynamicsSettings(BaseModel):
    """世界规模上限与物品动态增删开关配置。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    max_characters: int | None = Field(ge=1)
    max_locations: int | None = Field(ge=1)
    max_items: int | None = Field(ge=1)
    item_lifecycle: bool

    def limits(self) -> WorldLimits:
        """导出用于写入世界状态的容量上限快照。"""
        return WorldLimits(
            max_characters=self.max_characters,
            max_locations=self.max_locations,
            max_items=self.max_items,
        )

    def policies(self) -> WorldPolicies:
        """导出用于写入世界状态的动态策略快照。"""
        return WorldPolicies(item_lifecycle=self.item_lifecycle)


class LocationSpec(BaseModel):
    """解析完成后的单个地点定义。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    card: LocationCard
    neighbors: list[str]
    exits: list[str]


class CharacterSpec(BaseModel):
    """解析完成后的单个角色定义，包含角色设定、初始地点、目标树及是否允许退场。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    card: CharacterCard
    location_id: str = Field(min_length=1)
    goal_tree: GoalTree
    retirable: bool
    goal_invincible: bool


class ItemSpec(BaseModel):
    """初始物品定义。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    location_id: str = Field(min_length=1)
    holder: str | None
    attributes: dict[str, str]


class WorldConfig(BaseModel):
    """完整解析并校验后的世界配置对象。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    start_clock: str
    max_steps: int = Field(ge=1)
    memory: MemorySettings
    director: DirectorSettings
    dynamics: DynamicsSettings
    worldview: Worldview
    storyteller: StorytellerCard
    relations: dict[str, str]
    story: StoryPlan
    locations: list[LocationSpec] = Field(min_length=1)
    characters: list[CharacterSpec] = Field(min_length=1)
    items: list[ItemSpec]

    @property
    def limits(self) -> WorldLimits:
        """当前世界的容量上限。"""
        return self.dynamics.limits()

    @property
    def policies(self) -> WorldPolicies:
        """当前世界的动态策略。"""
        return self.dynamics.policies()

    @model_validator(mode="after")
    def _check_references(self) -> WorldConfig:
        location_ids = [spec.card.id for spec in self.locations]
        names = [spec.card.name for spec in self.characters]
        if len(set(location_ids)) != len(location_ids):
            msg = "地点 id 重复"
            raise ValueError(msg)
        if len(set(names)) != len(names):
            msg = "角色名重复"
            raise ValueError(msg)
        self._check_roster_references(location_ids)
        self._check_roster_caps(len(names), len(location_ids))
        self._check_item_references(location_ids, names)
        self._check_relations(names)
        self._check_steps(set(names), set(location_ids))
        return self

    def _check_steps(self, names: set[str], locations: set[str]) -> None:
        """拒绝无法由初始世界中的人物与物品核验的剧本引用。"""
        items = {item.name for item in self.items}
        for spec in self.characters:
            for step in spec.goal_tree.subs:
                if not valid_check(step.check, spec.card.name, names, locations, items):
                    msg = f"{spec.card.name} 的 {step.id} 完成条件含无效引用"
                    raise ValueError(msg)

    def _check_relations(self, names: list[str]) -> None:
        unknown = [name for name in self.relations if name not in names]
        if unknown:
            msg = f"剧情关系引用未知角色：{'、'.join(unknown)}"
            raise ValueError(msg)

    def _check_roster_references(self, location_ids: list[str]) -> None:
        for spec in self.characters:
            if spec.location_id not in location_ids:
                msg = f"角色 {spec.card.name} 引用了未知地点 {spec.location_id}"
                raise ValueError(msg)

    def _check_roster_caps(self, character_count: int, location_count: int) -> None:
        limits = self.limits
        if limits.max_characters is not None and character_count > limits.max_characters:
            msg = f"角色数 {character_count} 超过上限 {limits.max_characters}"
            raise ValueError(msg)
        if limits.max_locations is not None and location_count > limits.max_locations:
            msg = f"地点数 {location_count} 超过上限 {limits.max_locations}"
            raise ValueError(msg)
        if limits.max_items is not None and len(self.items) > limits.max_items:
            msg = f"物品数 {len(self.items)} 超过上限 {limits.max_items}"
            raise ValueError(msg)

    def _check_item_references(self, location_ids: list[str], names: list[str]) -> None:
        for item in self.items:
            if item.location_id not in location_ids:
                msg = f"物品 {item.name} 引用了未知地点 {item.location_id}"
                raise ValueError(msg)
            if item.holder is not None and item.holder not in names:
                msg = f"物品 {item.name} 引用了未知持有者 {item.holder}"
                raise ValueError(msg)

    def start_minutes(self) -> int:
        """将 ``start_clock``（"HH:MM"）换算为自零点起算的分钟数。"""
        hh, mm = self.start_clock.split(":", maxsplit=1)
        return int(hh) * 60 + int(mm)


class _RawMain(BaseModel):
    """剧本中的主线目标条目：包含目标文本及子目标全部完成时是否自动结项。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    close_on_subgoals: bool


class _RawGoal(BaseModel):
    """剧本中的角色初始目标：仅配置主线，具体子目标在运行过程中由角色自行拆解。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    main: _RawMain


class _PlannedGoal(_RawGoal):
    """显式验收条件的新版剧本。旧格式仍由角色在首拍自行拆解。"""

    steps: list[GoalStep] = Field(min_length=1)


class _RawLocation(BaseModel):
    """单文件剧本中的地点条目：环境描述与静态属性直接内联。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    attributes: dict[str, str]
    room: str | None = Field(min_length=1)
    neighbors: list[str]
    exits: list[str]


class _RawItem(BaseModel):
    """单文件剧本中的初始物品。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    location: str = Field(min_length=1)
    holder: str | None
    attributes: dict[str, str]


class _RawCharacter(BaseModel):
    """单文件剧本中的角色条目：人设、特性、记忆与初始目标全部内联。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    persona: str = Field(min_length=1)
    speech_style: str | None
    traits: dict[str, str]
    memories: list[str]
    location: str = Field(min_length=1)
    goal: _PlannedGoal | _RawGoal
    retirable: bool
    goal_invincible: bool


class _RawWhen(BaseModel):
    """世界触发器的匹配条件（事件类型、发生地点与涉及主体）。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    kind: WaitKind
    location: str | None
    subject: str | None


class _RawTimer(BaseModel):
    """定时剧情事件：到达指定时刻 ``at``（HH:MM）时触发一条环境事件。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    at: str = Field(min_length=1)
    text: str = Field(min_length=1)
    location: str = Field(min_length=1)
    propagation: Propagation


class _RawTrigger(BaseModel):
    """条件触发剧情事件：当事件流中出现满足 ``when`` 条件的事件时触发一次。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    when: _RawWhen
    text: str = Field(min_length=1)
    location: str = Field(min_length=1)
    propagation: Propagation


class _RawStory(BaseModel):
    """仅供导演参考的剧情规划：包含主线脉络（arc）、定时事件、条件触发器与人物走向。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    arc: str = Field(min_length=1)
    timers: list[_RawTimer]
    triggers: list[_RawTrigger]
    casting: dict[str, str]


class _RawWorldview(BaseModel):
    """剧本世界观配置：基础设定（statement）。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1)


class _RawMemory(BaseModel):
    """剧本中的记忆策略配置。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    cap: int = Field(ge=2)
    condense_keep: int = Field(ge=0)


class _RawStoryteller(BaseModel):
    """讲述者配置；所有字段必须显式写出。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    tendency: str = Field(min_length=1)


class _RawDirector(BaseModel):
    """剧本中的导演评估节奏配置。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    every: int = Field(ge=1)
    act_above: int = Field(ge=0, le=100)


class _RawDynamics(BaseModel):
    """剧本中的世界规模上限与动态策略配置。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    max_characters: int | None = Field(ge=1)
    max_locations: int | None = Field(ge=1)
    max_items: int | None = Field(ge=1)
    item_lifecycle: bool


class _RawWorld(BaseModel):
    """单文件剧本 JSON 的顶层结构；所有字段均为必填项。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    start_clock: str
    max_steps: int = Field(ge=1)
    worldview: _RawWorldview
    storyteller: _RawStoryteller
    relations: dict[str, str]
    memory: _RawMemory
    director: _RawDirector
    dynamics: _RawDynamics
    story: _RawStory
    locations: list[_RawLocation] = Field(min_length=1)
    characters: list[_RawCharacter] = Field(min_length=1)
    items: list[_RawItem]


@dataclass(frozen=True, slots=True)
class ConfigError(Exception):
    """剧本配置加载或校验失败时抛出的异常。"""

    path: Path
    detail: str

    @override
    def __str__(self) -> str:
        return f"{self.path} 加载失败：{self.detail}"


def load_config(path: Path) -> WorldConfig:
    """加载并校验单个剧本 JSON 文件。"""
    try:
        payload = cast("dict[str, object]", json.loads(path.read_text("utf-8")))
    except OSError as err:
        raise ConfigError(path, f"无法读取剧本 JSON：{err}") from err
    except json.JSONDecodeError as err:
        raise ConfigError(path, f"剧本 JSON 解析失败：{err}") from err
    try:
        raw = _RawWorld.model_validate(payload)
    except ValidationError as err:
        raise ConfigError(path, f"剧本结构不合法：{err}") from err
    try:
        locations = _resolve_locations(raw.locations, path)
        characters = _resolve_characters(raw.characters)
        story = _resolve_story(raw, path, locations, characters)
        return WorldConfig(
            name=path.stem,
            start_clock=raw.start_clock,
            max_steps=raw.max_steps,
            memory=MemorySettings(cap=raw.memory.cap, condense_keep=raw.memory.condense_keep),
            director=DirectorSettings(every=raw.director.every, act_above=raw.director.act_above),
            dynamics=DynamicsSettings(
                max_characters=raw.dynamics.max_characters,
                max_locations=raw.dynamics.max_locations,
                max_items=raw.dynamics.max_items,
                item_lifecycle=raw.dynamics.item_lifecycle,
            ),
            worldview=Worldview(statement=raw.worldview.statement),
            storyteller=StorytellerCard(
                name=raw.storyteller.name,
                tendency=raw.storyteller.tendency,
            ),
            relations=dict(raw.relations),
            items=[
                ItemSpec(
                    name=i.name,
                    location_id=i.location,
                    holder=i.holder,
                    attributes=dict(i.attributes),
                )
                for i in raw.items
            ],
            story=story,
            locations=locations,
            characters=characters,
        )
    except (KeyError, TypeError, ValueError) as err:
        raise ConfigError(path, str(err)) from err


def _resolve_story(
    raw: _RawWorld,
    path: Path,
    locations: list[LocationSpec],
    characters: list[CharacterSpec],
) -> StoryPlan:
    """校验剧情配置：把定时时刻换算为相对开局的分钟数，并组装世界触发器。"""
    story = raw.story
    location_ids = {spec.card.id for spec in locations}
    names = {spec.card.name for spec in characters}
    beat_ids = [beat.id for beat in (*story.timers, *story.triggers)]
    if len(set(beat_ids)) != len(beat_ids):
        raise ConfigError(path, "剧情节拍 id 重复")
    timers: list[WorldTimer] = []
    for beat in story.timers:
        if beat.location not in location_ids:
            raise ConfigError(path, f"剧情节拍 {beat.id} 引用未知地点 {beat.location}")
        try:
            hh, mm = beat.at.split(":", maxsplit=1)
            sh, sm = raw.start_clock.split(":", maxsplit=1)
            at_abs = (int(hh) * 60 + int(mm) - int(sh) * 60 - int(sm)) % (24 * 60)
        except ValueError as err:
            raise ConfigError(path, f"剧情节拍 {beat.id} 的 at 非法：{beat.at}") from err
        if at_abs == 0:
            raise ConfigError(path, f"剧情节拍 {beat.id} 时刻等于开始时刻")
        timers.append(
            WorldTimer(
                at=at_abs,
                text=beat.text,
                location_id=beat.location,
                propagation=beat.propagation,
            )
        )
    triggers: list[WorldTrigger] = []
    for beat in story.triggers:
        if beat.location not in location_ids:
            raise ConfigError(path, f"剧情节拍 {beat.id} 引用未知地点 {beat.location}")
        triggers.append(
            WorldTrigger(
                id=beat.id,
                kind=beat.when.kind,
                location=beat.when.location,
                subject=beat.when.subject,
                text=beat.text,
                location_id=beat.location,
                propagation=beat.propagation,
            )
        )
    unknown_cast = [name for name in story.casting if name not in names]
    if unknown_cast:
        raise ConfigError(path, f"剧情简报人物不在世界角色中：{'、'.join(unknown_cast)}")
    return StoryPlan(arc=story.arc, casting=dict(story.casting), timers=timers, triggers=triggers)


def _resolve_locations(raws: list[_RawLocation], path: Path) -> list[LocationSpec]:
    """校验地点邻接与一房一场景约束，并组装地点规格。"""
    specs: list[LocationSpec] = []
    room_owner: dict[str, str] = {}
    ids = {entry.id for entry in raws}
    for entry in raws:
        dangling = [neighbor for neighbor in entry.neighbors if neighbor not in ids]
        if dangling:
            raise ConfigError(
                path,
                f"地点 {entry.id} 邻接引用未知地点 {'、'.join(dangling)}",
            )
        dangling_exits = [target for target in entry.exits if target not in ids]
        if dangling_exits:
            raise ConfigError(
                path,
                f"地点 {entry.id} 出口引用未知地点 {'、'.join(dangling_exits)}",
            )
        if entry.room is not None:
            if entry.room in room_owner:
                first = room_owner[entry.room]
                msg = (
                    f"地点 {first} 与 {entry.id} 同属房间「{entry.room}」：同一房间不得拆成多个场景"
                )
                raise ConfigError(path, msg)
            room_owner[entry.room] = entry.id
        specs.append(
            LocationSpec(
                card=LocationCard(
                    id=entry.id,
                    name=entry.name,
                    description=entry.description,
                    attributes=dict(entry.attributes),
                ),
                neighbors=list(entry.neighbors),
                exits=list(entry.exits),
            )
        )
    return specs


def _resolve_characters(raws: list[_RawCharacter]) -> list[CharacterSpec]:
    """把内联人物设定组装为角色规格。"""
    return [
        CharacterSpec(
            card=CharacterCard(
                name=entry.name,
                persona=entry.persona,
                speech_style=entry.speech_style,
                traits=dict(entry.traits),
                memories=list(entry.memories),
            ),
            location_id=entry.location,
            goal_tree=_goal_tree(entry.goal),
            retirable=entry.retirable,
            goal_invincible=entry.goal_invincible,
        )
        for entry in raws
    ]


def _goal_tree(goal: _RawGoal) -> GoalTree:
    main = goal.main
    steps = goal.steps if isinstance(goal, _PlannedGoal) else []
    return GoalTree(
        main=MainGoal(text=main.text, close_on_subgoals=main.close_on_subgoals),
        subs=[
            SubGoal(id=f"台阶{idx}", text=step.text, check=step.check)
            for idx, step in enumerate(steps, 1)
        ],
    )
