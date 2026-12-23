"""强类型数据模型：定义共享数据结构与所有跨越 LLM 边界的输入输出结构。

各类配置模型、目标树、世界上限与策略均为不可变值对象；LLM 输出模型同样为只读且禁止额外字段。
下游代码直接操作通过校验的强类型对象，无需重复验证。
"""

from typing import Annotated, ClassVar, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

type Visibility = Literal["public", "private"]
type Propagation = Literal["normal", "loud"]
type Presence = Literal["present", "away"]

type GoalStatus = Literal["active", "completed", "failed", "suspended"]

type WaitKind = Literal["action", "environment", "speech", "goal", "any"]

GOAL_STATUS_LABELS: dict[GoalStatus, str] = {
    "active": "进行中",
    "completed": "已达成",
    "failed": "已受挫",
    "suspended": "已搁置",
}

# 目标必答条件：主线进入终态时必须确立新主线；主线进行中但没有子目标时必须拆分初始子目标。
type LegislativeMandate = Literal["mainline", "subgoals"]

# 场景描述的属性键名：裁决者通过 set_attribute 更新地点描述时使用该键，供 state 与 prompts 共用。
SCENE_DESCRIPTION_ATTRIBUTE: Final[str] = "description"

# 留场原因的属性键名：在地点配置中声明后会注入叙事提示词，为角色留在该场景提供现实理由。
HOLD_ATTRIBUTE: Final[str] = "留场原因"


class _Frozen(BaseModel):
    """不可变且禁止未知字段的值对象基类。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class _Output(_Frozen):
    """LLM 结构化输出模型的基类。"""


class StorytellerCard(_Frozen):
    """讲述者设定卡：定义引导故事走向与目标评估的叙事倾向。"""

    name: str = Field(min_length=1)
    tendency: str = Field(min_length=1)


class Worldview(_Frozen):
    """世界观设定：注入到所有提示词中的故事背景与前提。"""

    statement: str = Field(min_length=1)


class CharacterCard(_Frozen):
    """角色设定卡：包含固定身份字段与开放的附加特征字典。

    ``memories`` 为角色的初始长期记忆（过往经历）：按时间先后排列，一条记录一件事，
    在世界启动时写入角色的记忆列表。引擎在生成想法时会截取最近若干条，超出上限时自动压缩，
    随存档持久化且仅对该角色本人可见；性格底色写在 ``persona``，过往经历写在 ``memories``。
    """

    name: str = Field(min_length=1)
    persona: str = Field(min_length=1)
    speech_style: str | None = None
    traits: dict[str, str] = Field(default_factory=dict)
    memories: list[str] = Field(default_factory=list)


class LocationCard(_Frozen):
    """地点设定卡：包含固定地点信息与开放的附加属性字典。"""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    attributes: dict[str, str] = Field(default_factory=dict)


class SetAttribute(_Output):
    """设置角色、物品或地点的单个属性。"""

    kind: Literal["set_attribute"] = "set_attribute"
    actor: str | None = Field(default=None, min_length=1)
    subject: str = Field(min_length=1)
    attribute: str = Field(min_length=1)
    value: str


class MoveSubject(_Output):
    """将角色或物品移动到指定地点（物品还可同时更新持有者）。"""

    kind: Literal["move"] = "move"
    actor: str | None = Field(default=None, min_length=1)
    subject: str = Field(min_length=1)
    to_location: str = Field(min_length=1)
    container: str | None = Field(default=None, min_length=1)
    holder: str | None = None


class DepartSubject(_Output):
    """让一名在场角色暂时离场：其档案、目标、记忆和持有物保留，最后所在地点不变。

    只有角色已经明确越过可模拟的场景边界时才可提交此变更；仅仅说打算离开、
    走到门边、上车或发动车辆都不足以离场。
    """

    kind: Literal["depart"] = "depart"
    actor: str | None = Field(default=None, min_length=1)
    subject: str = Field(min_length=1)
    destination_note: str | None = Field(default=None, min_length=1)


type SpeechAct = Literal["ask", "request", "commit", "refuse", "state", "other"]


class Speech(_Frozen):
    """原话和对话行为。addressee 是对话对象，visibility 决定是否只有双方能听见。"""

    speaker: str = Field(pattern=r"\S")
    addressee: str | None = None
    visibility: Visibility = "public"
    text: str = Field(pattern=r"\S")
    act: SpeechAct = "other"
    topic: str = ""

    @model_validator(mode="before")
    @classmethod
    def _migrate_listener(cls, data: object) -> object:
        """把旧存档中的 listener 一次迁移为 addressee 与 visibility。"""
        if not isinstance(data, dict):
            return data
        payload = cast("dict[str, object]", data)
        if "listener" not in payload:
            return payload
        updated = dict(payload)
        legacy = updated.pop("listener")
        if legacy is not None:
            if "addressee" not in updated:
                updated["addressee"] = legacy
            if "visibility" not in updated:
                updated["visibility"] = "private"
        elif "visibility" not in updated:
            updated["visibility"] = "public"
        return updated


class SpeechCheck(_Frozen):
    """预先指定的发言人、听众、行为、议题与原话中的必要词组。"""

    kind: Literal["speech"] = "speech"
    speaker: str = Field(min_length=1)
    audience: str = Field(min_length=1)
    act: SpeechAct
    topic: str = ""
    terms: list[Annotated[str, Field(pattern=r"\S")]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_topic_or_terms(self) -> SpeechCheck:
        """避免 speech 检查缺少议题与原话词组而退化成任意发言都完成。"""
        if not self.topic.strip() and not self.terms:
            msg = "speech 检查必须填写 topic 或 terms"
            raise ValueError(msg)
        return self


type GoalCheck = Annotated[
    DepartSubject | MoveSubject | SetAttribute | SpeechCheck, Field(discriminator="kind")
]


def valid_check(
    check: GoalCheck | None, owner: str, names: set[str], locations: set[str], items: set[str]
) -> bool:
    """脚本和运行时生成的验收条件共用同一套对象引用规则。"""
    if check is None:
        return True
    if isinstance(check, SpeechCheck):
        return (
            check.speaker != check.audience
            and {check.speaker, check.audience} <= names
            and owner in {check.speaker, check.audience}
            and bool(check.topic.strip())
        )
    if check.actor is not None and check.actor not in names:
        return False
    if isinstance(check, DepartSubject):
        return check.subject in names
    if isinstance(check, MoveSubject):
        return _valid_move(check, names, locations, items)
    return check.subject in names | items | locations and not check.attribute.startswith("私密/")


def _valid_move(check: MoveSubject, names: set[str], locations: set[str], items: set[str]) -> bool:
    if check.subject in names:
        return check.to_location in locations and not check.container and not check.holder
    return (
        check.subject in items
        and check.to_location in locations
        and check.holder in names | {None}
        and check.container in items | {None}
        and check.container != check.subject
        and not (check.holder and check.container)
    )


class GoalStep(_Frozen):
    """立项时绑定预期行动或发言，结算时只读核对，绝不直接执行。"""

    text: str = Field(min_length=1)
    check: GoalCheck


class SubGoal(_Frozen):
    """服务于主线的单个子目标；``requires`` 用于声明前置依赖关系（并行或串行）。"""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    check: GoalCheck | None = None
    requires: list[str] = Field(default_factory=list)
    status: GoalStatus = "active"
    note: str = ""


class MainGoal(_Frozen):
    """驱动角色行动的当前主线目标。"""

    text: str = Field(min_length=1)
    status: GoalStatus = "active"
    note: str = ""
    close_on_subgoals: bool = True


class GoalTree(_Frozen):
    """角色的目标树：包含一条主线与若干子目标分支。

    当子目标的 ``requires`` 依赖全部达成后，该子目标即进入可执行状态；
    无依赖的子目标可并行推进，链式依赖的子目标则按顺序依次推进。
    """

    main: MainGoal
    subs: list[SubGoal] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_subgoals(self) -> GoalTree:
        ids = [sub.id for sub in self.subs]
        if len(set(ids)) != len(ids):
            msg = "子目标 id 重复"
            raise ValueError(msg)
        known = set(ids)
        for sub in self.subs:
            dangling = [req for req in sub.requires if req not in known]
            if dangling:
                msg = f"子目标 {sub.id} 依赖不存在的子目标：{dangling}"
                raise ValueError(msg)
        return self

    def find(self, node: str) -> MainGoal | SubGoal | None:
        """按节点标识查找主线（``main``）或指定 id 的子目标。"""
        if node == "main":
            return self.main
        return next((sub for sub in self.subs if sub.id == node), None)

    def ready(self) -> list[SubGoal]:
        """返回所有处于进行中且前置依赖已全部达成的子目标。"""
        done = {sub.id for sub in self.subs if sub.status == "completed"}
        return [sub for sub in self.subs if sub.status == "active" and set(sub.requires) <= done]

    def blocked(self) -> list[SubGoal]:
        """返回所有处于进行中但仍有前置依赖未完成的子目标。"""
        ready_ids = {sub.id for sub in self.ready()}
        return [sub for sub in self.subs if sub.status == "active" and sub.id not in ready_ids]

    def all_subs_terminal(self) -> bool:
        """判断所有子目标是否都已离开进行中状态。"""
        return all(sub.status != "active" for sub in self.subs)

    def all_subs_completed(self) -> bool:
        """判断是否存在子目标且所有子目标均已达成。"""
        return bool(self.subs) and all(sub.status == "completed" for sub in self.subs)


class WorldLimits(_Frozen):
    """世界内实体数量的硬上限；``None`` 表示不设上限。"""

    max_characters: int | None = Field(default=None, ge=1)
    max_locations: int | None = Field(default=None, ge=1)
    max_items: int | None = Field(default=None, ge=1)


class WorldPolicies(_Frozen):
    """裁决者变更策略配置：角色名册与地图对模型封闭，增删角色和地点仅限玩家与引擎接口。"""

    item_lifecycle: bool = True


class SpawnItem(_Output):
    """在指定地点生成一件新物品。"""

    kind: Literal["spawn_item"] = "spawn_item"
    actor: str | None = Field(default=None, min_length=1)
    name: str = Field(min_length=1)
    location_id: str = Field(min_length=1)
    holder: str | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


class RemoveItem(_Output):
    """销毁或消耗一件现有物品。"""

    kind: Literal["remove_item"] = "remove_item"
    actor: str | None = Field(default=None, min_length=1)
    subject: str = Field(min_length=1)


class UpdateGoal(_Output):
    """更新角色目标树中的某个节点（主线或子目标）。"""

    kind: Literal["update_goal"] = "update_goal"
    subject: str = Field(min_length=1)
    node: str = "main"
    status: GoalStatus | None = None
    note: str | None = None
    text: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _check_non_empty(self) -> UpdateGoal:
        empty = self.status is None and self.note is None and self.text is None
        if empty:
            msg = "status/note/text 至少填一项"
            raise ValueError(msg)
        return self


class AddSubGoal(_Output):
    """向角色当前的目标树新增一个子目标分支。"""

    kind: Literal["add_subgoal"] = "add_subgoal"
    subject: str = Field(min_length=1)
    sub: SubGoal


class SetMainline(_Output):
    """为角色开启一条新主线（及配套子目标），原目标树归档到历史记录中。"""

    kind: Literal["set_mainline"] = "set_mainline"
    subject: str = Field(min_length=1)
    main: MainGoal
    subs: list[SubGoal] = Field(default_factory=list)


class SpawnCharacter(_Output):
    """在指定地点引入一名新角色。"""

    kind: Literal["spawn_character"] = "spawn_character"
    card: CharacterCard
    location: str = Field(min_length=1)
    mainline: str = Field(min_length=1)
    subs: list[SubGoal] = Field(default_factory=list)


class RetireCharacter(_Output):
    """将一名角色移出当前模拟；其持有的物品留在原地。"""

    kind: Literal["retire_character"] = "retire_character"
    subject: str = Field(min_length=1)


class ReturnSubject(_Output):
    """让一名暂时离场的角色回到一个已登记地点；由受控 API 或引擎机制提交。"""

    kind: Literal["return"] = "return"
    subject: str = Field(min_length=1)
    location_id: str = Field(min_length=1)


class SpawnLocation(_Output):
    """在世界中开辟一个新地点。"""

    kind: Literal["spawn_location"] = "spawn_location"
    card: LocationCard


class RetireLocation(_Output):
    """关闭一个空地点；地点信息会归档保留，以便渲染历史事件。"""

    kind: Literal["retire_location"] = "retire_location"
    subject: str = Field(min_length=1)


class ScheduleEvent(_Output):
    """在指定的世界绝对分钟数预约一条未来事件。

    ``at`` 与世界时钟使用同一时间轴（绝对分钟）；只允许预约未来时刻（由 ``apply_change``
    校验 ``at > clock``），到点后由引擎触发为环境事件。
    """

    kind: Literal["schedule_event"] = "schedule_event"
    at: int = Field(ge=0)
    text: str = Field(min_length=1)
    location_id: str = Field(min_length=1)
    propagation: Propagation = "normal"


class WorldTimer(_Frozen):
    """运行期的定时事件条目，在 ``apply_change`` 落账时生成。

    字段与 :class:`ScheduleEvent` 对应（不含 ``kind`` 字段），属于世界运行状态而非模型输出。
    """

    at: int = Field(ge=0)
    text: str = Field(min_length=1)
    location_id: str = Field(min_length=1)
    propagation: Propagation = "normal"


class WorldTrigger(_Frozen):
    """按事件条件触发的剧情节点，匹配成功后一次性触发。

    匹配维度与角色等待机制一致（按 ``kind``、``location``、``subject`` 确定性匹配，不调模型）；
    一旦命中即生成环境事件并从队列移除。由剧本 ``story.triggers`` 中的 ``when`` 条目加载生成。
    """

    id: str = Field(min_length=1)
    kind: WaitKind = "any"
    location: str | None = None
    subject: str | None = None
    text: str = Field(min_length=1)
    location_id: str = Field(min_length=1)
    propagation: Propagation = "normal"


class StoryBrief(_Frozen):
    """仅供导演参考的剧情简报：包含整体故事弧线与各角色的剧情定位。

    只会注入导演提示词的“剧情简报”小节，对角色、叙事者与裁决者一律隐藏，
    确保未来的剧情安排与幕后设定不会提前泄露给角色。
    """

    arc: str | None = None
    casting: dict[str, str] = Field(default_factory=dict)


class StoryPlan(_Frozen):
    """解析完成后的完整剧情编排：包含导演剧情简报以及初始定时器与世界触发器。

    ``timers`` 是由 ``at`` 条目换算出的初始定时器（在初始化时写入 ``WorldState.timers``）；
    ``triggers`` 是由 ``when`` 条目生成的世界触发器（匹配后生成一次性环境事件）。
    """

    arc: str | None = None
    casting: dict[str, str] = Field(default_factory=dict)
    timers: list[WorldTimer] = Field(default_factory=list)
    triggers: list[WorldTrigger] = Field(default_factory=list)


SceneChange = Annotated[
    SetAttribute | MoveSubject | SpawnItem | RemoveItem | DepartSubject, Field(discriminator="kind")
]

StateChange = Annotated[
    SetAttribute
    | MoveSubject
    | SpawnItem
    | RemoveItem
    | UpdateGoal
    | AddSubGoal
    | SetMainline
    | SpawnCharacter
    | RetireCharacter
    | DepartSubject
    | ReturnSubject
    | SpawnLocation
    | RetireLocation
    | ScheduleEvent,
    Field(discriminator="kind"),
]

# 单次主动等待的最大时长上限（分钟，即一天）：用于限制 until_offset。
_WAIT_OFFSET_MAX: Final[int] = 1440

type EntityChange = (
    SetAttribute | MoveSubject | SpawnItem | RemoveItem | DepartSubject | ReturnSubject
)

type GoalChange = UpdateGoal | AddSubGoal | SetMainline

type RosterChange = SpawnCharacter | RetireCharacter | SpawnLocation | RetireLocation

type PresenceChange = DepartSubject | ReturnSubject

type TimerChange = ScheduleEvent


class WaitSpec(_Output):
    """角色在想法生成时声明的等待条件：挂起直到匹配事件发生或到达截止时间。

    ``kind`` 为要等待的事件类别（``any`` 表示任意类别）；``subject`` 为要等待的角色名；
    ``location`` 只能填当前所在地点 id 或留空（表示不限地点），防止利用等待机制跨场景窥探；
    ``until_offset`` 为预计等待的分钟数，留空则由引擎按默认上限兜底。
    """

    kind: WaitKind = "any"
    location: str | None = None
    subject: str | None = None
    until_offset: int | None = Field(default=None, ge=1, le=_WAIT_OFFSET_MAX)


class DeliberationOutput(_Output):
    """角色第一人称的内心想法与下一步行动打算。

    ``new_mainline`` 与 ``new_subgoals`` 为目标维护字段：当主线已结束时必须填写新主线，
    当主线进行中但尚无子目标时必须填写初始子目标；由引擎校验并转换为状态变更统一结算。
    """

    thoughts: str = Field(min_length=1, max_length=600)
    intention: str = Field(min_length=1)
    speech: str | None = None  # 台词意图：打算顺口说出的一句话，不开口则留空
    horizon_minutes: int = Field(default=15, ge=1, le=600)  # 该打算预计持续的分钟数
    targets: list[str] = Field(default_factory=list)  # 动作直接涉及的在场角色名
    wait: WaitSpec | None = None  # 原地等待条件：仅在明确等人、等信号或等到某时刻时填写
    new_mainline: str | None = Field(default=None, min_length=1)  # 旧主线结束后的新主线
    new_subgoals: list[GoalStep] = Field(default_factory=list)  # 尚无子目标时拆出的初始步骤


class GoalProgress(_Output):
    """导演对单个角色目标树中某个节点的状态判定。

    只报告进展、受挫或搁置。完成由事件条件判定。
    """

    name: str = Field(min_length=1)
    node: str = "main"
    evidence: str = ""
    note: str = ""
    status: GoalStatus | None = None


class PendingResolution(_Frozen):
    """需要导演在本轮给出明确结论的目标节点（由目标树健康检查检出）。

    ``exhausted``：主线仍处于进行中，但所有子目标均已结束（无可执行步骤）；
    ``stalled``：进行中的节点已连续多个评估周期没有任何进展。
    """

    name: str = Field(min_length=1)
    node: str = Field(min_length=1)
    reason: Literal["exhausted", "stalled"] = "stalled"


class IntentCorrection(_Output):
    """导演向偏离目标的角色下发的行动纠偏提示。

    仅针对当前行动打算未能推进目标的角色；``directive`` 是一句具体可执行的行动提醒，
    原文仅供复盘，角色只接收重想信号。
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    name: str = Field(min_length=1)
    directive: str = Field(min_length=1)


class DirectorOutput(_Output):
    """导演单次评估的完整输出：目标节点进展判定、整体戏剧张力与行动纠偏提示。

    设置 ``extra="ignore"`` 以忽略模型额外附加的未知字段；所有状态变更仍统一经 ``apply_change``。
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    progress: list[GoalProgress] = Field(default_factory=list)
    tension: int = Field(default=0, ge=0, le=100)
    corrections: list[IntentCorrection] = Field(default_factory=list)


class CondenseOutput(_Output):
    """将多条早期记忆压缩合成为一条摘要的模型输出。"""

    summary: str = Field(min_length=1)
