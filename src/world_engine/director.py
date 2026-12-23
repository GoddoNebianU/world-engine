"""导演判定模块：负责目标进展结算、目标树健康检查、停滞主线自动搁置，以及向偏离目标的角色下发纠偏指令。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from world_engine.events import WorldEvent, goal_milestone_event
from world_engine.schemas import (
    GOAL_STATUS_LABELS,
    DepartSubject,
    GoalChange,
    GoalStatus,
    GoalTree,
    MoveSubject,
    PendingResolution,
    SetAttribute,
    SetMainline,
    SpeechCheck,
    SubGoal,
    UpdateGoal,
)
from world_engine.state import Applied, Rejected

if TYPE_CHECKING:
    from world_engine.events import EventLog
    from world_engine.schemas import DirectorOutput, GoalCheck, StateChange
    from world_engine.state import ChangeOutcome, Minutes, WorldState

# 连续多少个导演评估周期没有产生目标里程碑时，将该节点列入「久悬」待收口清单。
_STALL_ROUNDS: Final[int] = 5

# 当主线仍处于进行中、但所有子目标均已结项（路径耗尽）且连续多少个评估周期仍未由导演给出终局时，
# 由系统自动将该主线置为已搁置（suspended）。
_EXHAUST_ROUNDS: Final[int] = 2


@dataclass(frozen=True, slots=True)
class DirectorResult:
    """导演单次评估的结算结果，包含已生效的目标更新、里程碑事件、纠偏指令以及被忽略或拒绝的条目。"""

    unknown_names: tuple[str, ...] = ()
    rejected_goal_updates: tuple[str, ...] = ()
    applied_updates: tuple[str, ...] = ()
    goal_events: tuple[WorldEvent, ...] = ()
    applied_corrections: tuple[str, ...] = ()


def pending_resolutions(
    state: WorldState, events: EventLog, *, every: int
) -> list[PendingResolution]:
    """扫描所有角色的目标树，找出子目标已全部结项（路径耗尽）或长期无进展（久悬）的进行中节点。"""
    horizon = _STALL_ROUNDS * every
    last_step: dict[tuple[str, str], int] = {}
    for event in events:
        if event.kind == "goal" and event.owner_name is not None and event.goal_node is not None:
            last_step[(event.owner_name, event.goal_node)] = event.step
    pending: list[PendingResolution] = []
    for character in state.characters.values():
        if not character.is_present or character.goal_invincible:
            continue  # 离场者与受保护角色不进入强制收口清单。
        tree = character.goal_tree
        # 已结项的主线无需再上报，后续立新主线由角色思考阶段负责。
        if tree.main.status == "active":
            if tree.subs and tree.all_subs_terminal():
                pending.append(
                    PendingResolution(name=character.name, node="main", reason="exhausted")
                )
            elif state.step - last_step.get((character.name, "main"), 0) >= horizon:
                pending.append(
                    PendingResolution(name=character.name, node="main", reason="stalled")
                )
        for sub in tree.subs:
            stalled = state.step - last_step.get((character.name, sub.id), 0) >= horizon
            if sub.status == "active" and stalled:
                pending.append(
                    PendingResolution(name=character.name, node=sub.id, reason="stalled")
                )
    return pending


def enforce_exhausted_mains(
    state: WorldState, events: EventLog, *, every: int, t: Minutes
) -> list[WorldEvent]:
    """对子目标已全部结项、且超过宽限轮数仍未结项的主线自动执行搁置，并返回生成的里程碑事件。"""
    last_round: dict[str, int] = {}
    for event in events:
        if event.kind == "goal" and event.owner_name is not None:
            last_round[event.owner_name] = event.step // every
    milestones: list[WorldEvent] = []
    for character in state.characters.values():
        if not character.is_present or character.goal_invincible:
            continue  # 离场者与受保护角色的主线不会被系统自动挂起。
        tree = character.goal_tree
        stuck = (
            tree.main.status == "active"
            and tree.subs
            and tree.all_subs_terminal()
            and state.step // every - last_round.get(character.name, 0) >= _EXHAUST_ROUNDS
        )
        if not stuck:
            continue
        outcome, minted = settle_goal_change(
            state,
            UpdateGoal(
                subject=character.name,
                node="main",
                status="suspended",
                note="所有子目标已结项且连续多个评估周期未决，由系统自动搁置",
            ),
            t,
        )
        if isinstance(outcome, Applied):
            milestones.extend(minted)
    return milestones


def settle_goal_change(
    state: WorldState, change: GoalChange, t: Minutes
) -> tuple[ChangeOutcome, list[WorldEvent]]:
    """执行单条目标变更；当节点状态发生变化、立下新主线或新增子目标时，生成对应的目标里程碑事件。"""
    character = state.characters.get(change.subject)
    if character is None:
        return state.apply_change(change), []
    old_tree = character.goal_tree  # apply_change 采用写时复制，old_tree 仍保留变更前的状态
    outcome = state.apply_change(change)
    if isinstance(outcome, Rejected):
        return outcome, []
    new_tree = character.goal_tree
    if isinstance(change, SetMainline):
        archived = GOAL_STATUS_LABELS[old_tree.main.status]
        return outcome, [
            goal_milestone_event(
                t,
                state.step,
                character,
                node="main",
                summary=(
                    f"立下新主线「{new_tree.main.text}」"
                    f"（旧主线「{old_tree.main.text}」{archived}归档）"
                ),
            )
        ]
    milestones: list[WorldEvent] = []
    before = _node_statuses(old_tree)
    for node, status in _node_statuses(new_tree).items():
        if before.get(node) == status:
            continue
        if node not in before:
            sub = new_tree.find(node)
            text = sub.text if sub is not None else ""
            summary = f"新增子目标「{node}」：{text}"
        elif node == "main":
            label = GOAL_STATUS_LABELS[status]
            auto_closed = isinstance(change, UpdateGoal) and change.node != "main"
            tail = "（子目标全部了结，主线自动收口）" if auto_closed else ""
            summary = f"主线「{new_tree.main.text}」{label}{tail}"
        else:
            summary = f"子目标「{node}」{GOAL_STATUS_LABELS[status]}"
        milestones.append(
            goal_milestone_event(t, state.step, character, node=node, summary=summary)
        )
    return outcome, milestones


def _node_statuses(tree: GoalTree) -> dict[str, GoalStatus]:
    """提取目标树各节点的状态映射，将 main 放在末尾，使主线自动收口事件排在子目标事件之后。"""
    statuses: dict[str, GoalStatus] = {sub.id: sub.status for sub in tree.subs}
    statuses["main"] = tree.main.status
    return statuses


def _matches_check(state: WorldState, check: GoalCheck, effect: StateChange) -> bool:
    """核对立项时指定的对象与结果，避免用同一拍的其他动作冒充完成。"""
    if isinstance(check, SpeechCheck):
        return False
    if check.actor and getattr(effect, "actor", None) != check.actor:
        return False
    if isinstance(check, DepartSubject):
        actor = state.characters.get(check.subject)
        return (
            isinstance(effect, DepartSubject)
            and effect.subject == check.subject
            and actor is not None
            and not actor.is_present
        )
    if isinstance(check, MoveSubject):
        if not isinstance(effect, MoveSubject) or effect.subject != check.subject:
            return False
        location = state.resolve_location_ref(check.to_location)
        return (
            location is not None
            and state.resolve_location_ref(effect.to_location) is location
            and effect.holder == check.holder
            and effect.container == check.container
        )
    return isinstance(effect, SetAttribute) and (
        effect.subject,
        effect.attribute,
        effect.value,
    ) == (check.subject, check.attribute, check.value)


def _fulfilled(state: WorldState, check: GoalCheck, event: WorldEvent) -> bool:
    """私语只允许参与者核验，同一条原话须同时满足议题、行为与原话词组条件。"""
    if not isinstance(check, SpeechCheck):
        return event.visibility == "public" and any(
            _matches_check(state, check, e) for e in event.effects
        )
    if check.audience not in (event.present_names or []):
        return False
    return any(
        line.speaker == check.speaker
        and line.act == check.act
        and (not check.topic or line.topic == check.topic)
        and all(term in line.text for term in check.terms)
        and (
            event.visibility == "public"
            or (line.visibility == "private" and line.addressee == check.audience)
        )
        for line in event.lines
    )


def observed_completions(state: WorldState, event: WorldEvent) -> list[UpdateGoal]:
    """用听众实际见证的行动或原话结算已就绪的步骤。"""
    if not event.effects and not event.lines:
        return []
    return [
        UpdateGoal(
            subject=name,
            node=step.id,
            status="completed",
            note=f"第{event.step}拍在{event.location_id}核实。",
        )
        for name in event.present_names or []
        if (tree := state.characters[name].goal_tree).main.status == "active"
        for step in tree.ready()
        if step.check is not None and _fulfilled(state, step.check, event)
    ]


def apply_director_verdict(
    state: WorldState, verdict: DirectorOutput, t: Minutes
) -> DirectorResult:
    """应用导演的目标判定与意图纠偏指令，生成相应的目标里程碑事件。"""
    unknown: list[str] = []
    rejected: list[str] = []
    applied: list[str] = []
    milestones: list[WorldEvent] = []
    seen: set[tuple[str, str]] = set()
    for entry in verdict.progress:
        if entry.name not in state.characters:
            unknown.append(f"{entry.name}.{entry.node}")
            continue
        character = state.characters[entry.name]
        tree = character.goal_tree
        key = (entry.name, entry.node)
        target = tree.find(entry.node)
        if isinstance(target, SubGoal) and target not in tree.ready():
            continue
        if key in seen or (target and target.status != "active"):
            continue
        if entry.status == "completed":
            rejected.append(f"{entry.name}.{entry.node}（只有当拍条件核验可以判定完成）")
            continue
        if not character.is_present:
            continue
        seen.add(key)
        if entry.node != "main" and tree.main.status != "active":
            continue  # 主线已结项时，不再更新其下属子目标
        outcome, events = settle_goal_change(
            state,
            UpdateGoal(subject=entry.name, node=entry.node, status=entry.status, note=entry.note),
            t,
        )
        if isinstance(outcome, Rejected):
            rejected.append(f"{entry.name}.{entry.node}（{outcome.reason}）")
        else:
            applied.append(outcome.summary)
            milestones.extend(events)
    corrections = _apply_corrections(state, verdict, unknown)
    return DirectorResult(
        unknown_names=tuple(unknown),
        rejected_goal_updates=tuple(rejected),
        applied_updates=tuple(applied),
        goal_events=tuple(milestones),
        applied_corrections=corrections,
    )


def _apply_corrections(
    state: WorldState, verdict: DirectorOutput, unknown: list[str]
) -> tuple[str, ...]:
    """向角色写入纠偏指令：同一角色只取第一条，跳过玩家注入的意图与未知角色名。"""
    seen: set[str] = set()
    applied: list[str] = []
    for correction in verdict.corrections:
        if correction.name in seen:
            continue
        character = state.characters.get(correction.name)
        if character is None:
            unknown.append(f"{correction.name}.correction")
            continue
        if not character.is_present:
            continue
        seen.add(correction.name)
        standing = character.standing
        if standing is not None and standing.from_player:
            continue  # 玩家手动注入的意图始终优先，不受导演纠偏覆盖
        character.directive = correction.directive
        applied.append(f"{character.name}：{correction.directive}")
    return tuple(applied)
