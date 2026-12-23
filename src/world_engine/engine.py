"""按节拍推进的主循环：角色表态 -> 按场景模拟 -> 结算状态变更。

每个角色的 ``next_free`` 决定了下次行动时间；世界时钟每次推进到最早的时间边界，
同一场景内所有就绪角色在同一拍里并行生成想法与行动打算，再由模拟管线合成为一段连贯的场景叙事。
不同场景之间并行模拟，天然互不干扰。处于等待状态的角色会挂起到截止时间，期间不生成想法、
不调用模型，直到拍首到点或拍尾事件匹配时被唤醒。
具体的调度逻辑在 scheduling.py，目标生成与表态结算在 legislation.py，目标判定与纠偏在 director.py，
本模块只负责整体流程编排。
"""  # allow: SIZE_OK — 主循环编排核心：节拍调度、想法生成与状态变更结算。

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import anyio
from pydantic import ValidationError

from world_engine.dialogue import fresh_lines
from world_engine.director import observed_completions, settle_goal_change
from world_engine.errors import EngineAbortedError, first_error
from world_engine.events import EventLog, WorldEvent, retire_milestone_event
from world_engine.injection import Injected, InjectOutcome, UnknownCharacter
from world_engine.legislation import (
    legislative_mandate,
    mandate_satisfied,
    settle_declaration,
    stash_legislation,
)
from world_engine.llm import LLMClient, LLMFormatError
from world_engine.prompts import (
    CharacterContext,
    IntentionEntry,
    deliberation_messages,
    perceive_context,
)
from world_engine.scheduling import (
    fire_due_timers,
    fire_world_triggers,
    has_due_timer,
    has_due_waiter,
    has_ready_actor,
    has_runway,
    next_boundary,
    wake_due_waiters,
    wake_matching_waiters,
)
from world_engine.schemas import (
    DeliberationOutput,
    DepartSubject,
    MoveSubject,
    Propagation,
    RemoveItem,
    RetireCharacter,
    RetireLocation,
    ReturnSubject,
    ScheduleEvent,
    SetAttribute,
    SpawnCharacter,
    SpawnItem,
    SpawnLocation,
    StateChange,
    SubGoal,
)
from world_engine.simulation import IntentionBundle, SimulationPipeline
from world_engine.state import (
    Applied,
    CharacterState,
    Minutes,
    Rejected,
    StandingIntention,
    WorldState,
    initial_state,
)
from world_engine.store import StoreError
from world_engine.upkeep import UpkeepDeps, run_director, update_memories

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from world_engine.config import WorldConfig
    from world_engine.schemas import CharacterCard, GoalChange, LocationCard, SceneChange
    from world_engine.simulation.models import SceneDecision
    from world_engine.store import RunStore

# 用于检测角色想法是否出戏的关键词：命中任意一个就会触发一次重试，误判最多多调一次模型。
# 刻意不包含“剧本”“角色”等词，因为编剧或演员类角色在正常台词里也会提到它们。
_META_THOUGHT_MARKERS: frozenset[str] = frozenset(
    {
        "作为AI",
        "语言模型",
        "AI助手",
        "拒绝扮演",
        "不该被写成",
        "不应该被写成",
        "这一条线，我不接",
    }
)


def _is_meta_thought(text: str) -> bool:
    return any(marker in text for marker in _META_THOUGHT_MARKERS)


# 单拍叙事消耗时长的上限（分钟）：防止裁决者虚报过长时间导致角色长时间掉出循环。
_MAX_BEAT_MINUTES: int = 120


def _clamp_time_passed(minutes: int, log: logging.Logger) -> int:
    """限制裁决出的时长在合理范围内：最少推进 1 分钟避免原地卡死，最多不超过单拍上限。"""
    clamped = min(max(minutes, 1), _MAX_BEAT_MINUTES)
    if minutes > _MAX_BEAT_MINUTES:
        log.warning("[引擎] 裁决时长超界截断 raw=%d clamp=%d", minutes, clamped)
    return clamped


# 玩家手动注入意图的默认持续时间（分钟）。
_PLAYER_HORIZON_MINUTES: int = 15


@dataclass(frozen=True, slots=True)
class SceneProposal:
    """单个场景本拍在冻结快照上生成的提案，尚未写入真实世界状态与事件日志。"""

    location_id: str
    bundle: IntentionBundle
    present: tuple[str, ...]
    declared_names: tuple[str, ...]
    legislation: tuple[GoalChange, ...]
    result: SceneDecision

    def errors(self, state: WorldState, present: set[str]) -> list[str]:
        """检查对话边界与角色在同一拍内的转场次数。"""
        errors = [
            "发言者和对话对象须为不同的在场角色；私语须指定对话对象。"
            for line in self.result.lines
            if line.speaker not in present
            or (
                line.addressee is not None
                and (line.addressee not in present or line.addressee == line.speaker)
            )
            or (line.visibility == "private" and line.addressee is None)
        ]

        moved: set[str] = set()
        for change in self.result.changes:
            if change.actor not in present and not (
                change.actor is None
                and isinstance(change, (MoveSubject, DepartSubject))
                and change.subject in present
            ):
                errors.append("每条物品操作或属性变更须用 actor 指定实际动手的在场角色全名。")
            if isinstance(change, (MoveSubject, DepartSubject)) and (
                person := state.resolve_character(change.subject)
            ):
                if person.name in moved:
                    errors.append("同一人本拍只能转场或离场一次。")
                moved.add(person.name)
        return errors


def _describe_effect(state: WorldState, change: StateChange) -> str:  # noqa: PLR0911
    """按实际通过准入的物理变更生成公开事实，不公开私有属性与目标。"""
    match change:
        case DepartSubject(subject=name):
            return f"{name}已离场。"
        case MoveSubject(subject=name, container=str(box)):
            return f"{name}放入{box}。"
        case MoveSubject(subject=name, to_location=destination, holder=holder):
            location = state.resolve_location_ref(destination)
            place = location.name if location else destination
            if state.resolve_character(name):
                return f"{name}动身前往{place}。"
            return f"{name}交由{holder}持有。" if holder else f"{name}放在{place}。"
        case SetAttribute(subject=name, attribute=key, value=value):
            return f"{name}的{key}变为{value.rstrip('。')}。"
        case SpawnItem(name=name, holder=holder):
            return f"{holder}拿出{name}。" if holder else f"现场出现{name}。"
        case RemoveItem(subject=name):
            return f"{name}已移除。"
        case _:
            msg = "非公开物理变更不能写入现场记录。"
            raise ValueError(msg)


class Engine:
    """Mutable by design (MUTABLE_OK): orchestrates state, events, LLM, persistence."""

    def __init__(self, config: WorldConfig, llm: LLMClient, store: RunStore | None = None) -> None:
        """Build a fresh world from a config."""
        self._config: WorldConfig = config
        self._llm: LLMClient = llm
        self._store: RunStore | None = store
        self._state: WorldState = initial_state(config)
        self._events: EventLog = EventLog()
        self._pipeline: SimulationPipeline = SimulationPipeline(llm)
        self._player_intentions: dict[str, str] = {}
        self._rethink: set[str] = set()
        self._log: logging.Logger = logging.getLogger("world_engine")
        self._persisted_step: int = self._state.step

    @classmethod
    def resume(cls, config: WorldConfig, llm: LLMClient, store: RunStore) -> Engine:
        """Rebuild an engine from a saved run."""
        engine = cls(config, llm, store)
        engine._state = store.load_state()
        engine._events = store.load_events()
        engine._persisted_step = engine._state.step
        # 重建行动打算形成后收到的反馈，避免读档把已经执行过的行动再做一次。
        for event in engine._events:
            for name in event.influenced_names:
                person = engine._state.characters.get(name)
                if person and person.standing and person.standing.born <= event.start:
                    engine._rethink.add(name)
        for character in engine._state.characters.values():
            wait = character.waiting
            if wait is not None:
                # 若手动修改存档导致 next_free 早于等待截止时间，将其对齐回截止时间，避免循环空转。
                character.next_free = wait.until
        return engine

    def state(self) -> WorldState:
        """返回当前世界状态。"""
        return self._state

    def events(self) -> EventLog:
        """返回事件日志。"""
        return self._events

    @property
    def persisted_step(self) -> int:
        """已成功写入磁盘的节拍步数；中途中断的节拍不计入。"""
        return self._persisted_step

    def inject(self, name: str, intention: str) -> InjectOutcome:
        """为指定角色排入一条玩家意图，在该角色下一拍行动时生效。"""
        character = self._state.characters.get(name)
        if character is None or not character.is_present:
            return UnknownCharacter(name)
        self._player_intentions[name] = intention
        return Injected(name)

    def add_character(
        self,
        card: CharacterCard,
        location: str,
        mainline: str,
        subs: Sequence[SubGoal] = (),
    ) -> Applied | Rejected:
        """向世界中引入一名新角色。"""
        return self._submit(
            SpawnCharacter(card=card, location=location, mainline=mainline, subs=list(subs))
        )

    def retire_character(self, name: str) -> Applied | Rejected:
        """让一名角色退场，其持有的物品会留在原地。"""
        return self._submit(RetireCharacter(subject=name))

    def depart_character(self, name: str, note: str | None = None) -> Applied | Rejected:
        """让一名在场角色暂时离场；保留其档案、目标、记忆与持有物。"""
        return self._submit(DepartSubject(subject=name, destination_note=note))

    def return_character(self, name: str, location_id: str) -> Applied | Rejected:
        """让一名暂时离场的角色回到已登记地点，并记录回场事件。"""
        return self._submit(ReturnSubject(subject=name, location_id=location_id))

    def add_location(self, card: LocationCard) -> Applied | Rejected:
        """在世界中开辟一个新地点。"""
        return self._submit(SpawnLocation(card=card))

    def retire_location(self, location_id: str) -> Applied | Rejected:
        """关闭一个没有角色和物品的空地点。"""
        return self._submit(RetireLocation(subject=location_id))

    def remove_item(self, name: str) -> Applied | Rejected:
        """销毁或消耗一件物品。"""
        return self._submit(RemoveItem(subject=name))

    def schedule_event(
        self,
        at_minutes: int,
        text: str,
        location_id: str,
        propagation: Propagation = "normal",
    ) -> Applied | Rejected:
        """在指定的世界绝对分钟数预约一条未来事件。"""
        return self._submit(
            ScheduleEvent(
                at=at_minutes, text=text, location_id=location_id, propagation=propagation
            )
        )

    def _submit(self, change: StateChange) -> Applied | Rejected:
        retiring = (
            self._state.characters.get(change.subject)
            if isinstance(change, RetireCharacter)
            else None
        )
        before_location: str | None = None
        if isinstance(change, (DepartSubject, ReturnSubject)):
            character = self._state.characters.get(change.subject)
            before_location = character.location_id if character is not None else None
        outcome = self._state.apply_change(change)
        if isinstance(outcome, Rejected):
            self._log.warning(
                "[引擎] 玩家变更被拒绝 summary=%s reason=%s", outcome.summary, outcome.reason
            )
        else:
            self._log.info("[引擎] 玩家变更落账 summary=%s", outcome.summary)
            self._drop_retired_intention(change)
            if retiring is not None:
                witnesses = [c.name for c in self._state.characters_at(retiring.location_id)]
                self._events.append(
                    retire_milestone_event(
                        self._state.clock, self._state.step, retiring, witnesses=witnesses
                    )
                )
            if isinstance(change, ReturnSubject):
                self._append_presence_event(
                    change.subject,
                    f"{change.subject}回到{self._state.locations[change.location_id].name}。",
                    change.location_id,
                )
            elif isinstance(change, DepartSubject) and before_location is not None:
                place_name = self._state.locations[before_location].name
                self._append_presence_event(
                    change.subject,
                    f"{change.subject}离开了{place_name}。",
                    before_location,
                    include_subject=True,
                )
        return outcome

    def _append_presence_event(
        self,
        subject: str,
        text: str,
        location_id: str,
        *,
        include_subject: bool = False,
    ) -> None:
        """为玩家接口的回场/离场记录一条冻结观众名单的事件。"""
        witnesses = sorted({c.name for c in self._state.characters_at(location_id)})
        if include_subject and subject not in witnesses:
            witnesses = sorted([*witnesses, subject])
        self._events.append(
            WorldEvent(
                start=self._state.clock,
                end=None,
                step=self._state.step,
                kind="action",
                owner_name=subject,
                intention=text,
                result=text,
                prose=None,
                effects=[],
                lines=[],
                speakers=[],
                location_id=location_id,
                influenced_names=[subject],
                visibility="public",
                propagation="normal",
                goal_node=None,
                present_names=witnesses,
                nearby_names=[],
            )
        )

    def _drop_retired_intention(self, change: StateChange) -> None:
        """角色退场或暂时离场时一并清除其尚未消费的玩家注入意图。"""
        if isinstance(change, (RetireCharacter, DepartSubject)):
            _ = self._player_intentions.pop(change.subject, None)

    async def run(
        self,
        steps: int | None = None,
        *,
        forever: bool = False,
        after_step: Callable[[Engine], str | None] | None = None,
    ) -> None:
        """连续运行指定步数、无限运行，或直到回调函数返回 ``quit``。"""
        remaining: int | None
        if steps is not None:
            remaining = steps
        elif forever:
            remaining = None
        else:
            remaining = self._config.max_steps
        while remaining is None or remaining > 0:
            if not has_runway(self._state):
                break
            try:
                await self.advance()
            except Exception as err:
                try:
                    _ = self._persist(failure=err)
                except Exception:  # noqa: BLE001 — 落盘失败不能掩盖真正的运行错误
                    self._log.exception("[引擎] 失败状态落盘失败")
                raise
            _ = self._persist()
            if after_step is not None and after_step(self) == "quit":
                break
            if remaining is not None:
                remaining -= 1

    async def advance(self) -> None:
        """推进到下一个时间边界：在同一拍冻结快照上并行生成提案，全部通过后原子提交。"""
        live_state = self._state
        if not has_runway(live_state):
            return
        work = live_state.model_copy(deep=True)
        work.clock = next_boundary(work)
        if not has_ready_actor(work) and not has_due_timer(work) and not has_due_waiter(work):
            live_state.clock = work.clock
            return  # 没有就绪角色、到期定时器或到期等待者，世界时间停在当前边界
        live_events = self._events
        live_rethink = self._rethink
        live_player = self._player_intentions
        beat_start = len(live_events)
        work_events = EventLog(live_events)
        self._state = work
        self._events = work_events
        self._rethink = set(live_rethink)
        self._player_intentions = dict(live_player)
        started = time.monotonic()
        label = work.step + 1
        try:
            beat_events, _ = await self._run_scene_phase(label)
        except BaseException:
            # 场景或变更校验失败：整拍在隔离副本上产生的一切都不落回真实世界。
            self._state = live_state
            self._events = live_events
            self._rethink = live_rethink
            self._player_intentions = live_player
            raise
        work_player = self._player_intentions
        work_rethink = self._rethink
        self._state = live_state
        self._events = live_events
        for field_name in type(live_state).model_fields:
            setattr(live_state, field_name, getattr(work, field_name))
        for event in work_events.since(beat_start):
            live_events.append(event)
        live_player.clear()
        live_player.update(work_player)
        self._player_intentions = live_player
        self._rethink = work_rethink
        state = live_state
        if not beat_events:
            return
        _ = fire_world_triggers(state, live_events, live_events.since(beat_start), label, self._log)
        scene_end = len(live_events)
        observations = [
            (index, event)
            for index, event in enumerate(live_events.since(beat_start), beat_start + 1)
            if event.kind != "goal"
        ]
        for _, event in observations:
            self._rethink.update(n for n in event.influenced_names if n in state.characters)
        await self._maintain(state, observations)
        # 导演在维护阶段下发的目标里程碑同样会触发相关角色在下一拍重新思考。
        for event in live_events.since(scene_end):
            self._rethink.update(n for n in event.influenced_names if n in state.characters)
        # 扫描本拍产生的全部事件（叙事、定时器、导演里程碑、世界触发器），唤醒匹配条件的等待角色。
        wake_matching_waiters(state, self._rethink, live_events.since(beat_start), self._log)
        self._log.info(
            "[引擎] 节拍完成 beat=%d actions=%d clock=%s elapsed=%.1fs",
            state.step,
            len(beat_events),
            state.format_clock(),
            time.monotonic() - started,
        )

    async def _maintain(
        self, state: WorldState, observations: Sequence[tuple[int, WorldEvent]]
    ) -> None:
        """并发执行记忆整理与导演评估；任一路失败都终止本局。"""
        deps = UpkeepDeps(
            llm=self._llm,
            log=self._log,
            memory=self._config.memory,
            director=self._config.director,
        )
        try:
            async with anyio.create_task_group() as tg:
                _ = tg.start_soon(update_memories, deps, state, observations)
                if state.step % self._config.director.every == 0:
                    _ = tg.start_soon(run_director, deps, state, self._events)
        except ExceptionGroup as group:
            raise first_error(group) from group

    def _needs_rethink(self, character: CharacterState) -> bool:
        """判断角色是否需要重新生成想法：当前没有延续中的打算、打算已过期，或本轮受到了新事件影响。"""
        standing = character.standing
        return (
            standing is None
            or standing.expired_at(self._state.clock)
            or character.name in self._rethink
        )

    async def _run_scene_phase(  # noqa: C901, PLR0912 — 调度、提案、复核与发布顺序集中编排
        self, label: int
    ) -> tuple[list[WorldEvent], Minutes]:
        """在隔离状态上完成拍首调度、并行场景提案、准入复核与确定性发布。"""
        state = self._state
        # 到期唤醒与定时器触发都在拍首（角色表态之前）执行，避免空拍提前返回时漏掉到期检查；
        # 拍尾只负责按新产生的事件匹配唤醒等待者。
        wake_due_waiters(state, self._rethink, self._log)
        ready = sorted(
            (
                c
                for c in state.characters.values()
                if c.is_present and c.next_free <= state.clock and c.waiting is None
            ),
            key=lambda c: c.name,
        )
        by_scene: dict[str, list[CharacterState]] = {}
        for character in ready:
            by_scene.setdefault(character.location_id, []).append(character)
        beat_events: list[WorldEvent] = list(fire_due_timers(state, self._events, label, self._log))
        proposals_by_scene: dict[str, SceneProposal] = {}

        async def prepare(location_id: str, actors: list[CharacterState]) -> None:
            proposal = await self._prepare_scene(location_id, actors)
            if proposal is not None:
                proposals_by_scene[location_id] = proposal

        try:
            async with anyio.create_task_group() as tg:
                for location_id in sorted(by_scene):
                    _ = tg.start_soon(prepare, location_id, by_scene[location_id])
        except ExceptionGroup as group:
            raise first_error(group) from group
        proposals = [proposals_by_scene[loc] for loc in sorted(proposals_by_scene)]
        if proposals:
            proposals = await self._revise_rejected(proposals, state)
        locations_before = {
            name: character.location_id
            for name, character in state.characters.items()
            if character.is_present
        }
        state.step = label if beat_events or proposals else state.step
        # 按地点 ID 的确定顺序发布：先落状态变更与目标里程碑，再追加该场叙事。
        for proposal in proposals:
            time_passed = _clamp_time_passed(proposal.result.time_passed_minutes, self._log)
            effects = self._apply_changes(proposal.result.changes)
            for goal in proposal.legislation:
                self._settle_goal(goal)
            lines = fresh_lines(self._events, proposal.present, proposal.result.lines)
            public = [line for line in lines if line.visibility == "public"]
            facts = [
                (
                    f"{line.speaker}对{line.addressee}：「{line.text}」"
                    if line.addressee is not None
                    else f"{line.speaker}：「{line.text}」"
                )
                for line in public
            ]
            facts.extend(_describe_effect(state, change) for change in effects)
            record = "\n".join(facts) or "无人公开发言，现场没有可见变化。"
            prose = await self._pipeline.narrator.narrate(state, proposal.bundle, record)
            for name in proposal.declared_names:
                character = state.characters.get(name)
                if character is not None and character.is_present:
                    character.next_free = Minutes(state.clock + time_passed)
            event = WorldEvent(
                start=state.clock,
                end=None,
                step=label,
                kind="narrative",
                owner_name=None,
                intention="；".join(
                    f"{entry.name}：{entry.intention}"
                    for entry in proposal.bundle.character_intents
                ),
                result=record,
                prose=prose.narrative,
                effects=effects,
                lines=public,
                speakers=[line.speaker for line in public],
                location_id=proposal.location_id,
                influenced_names=list(proposal.present),
                visibility="public",
                propagation="normal",
                goal_node=None,
                present_names=list(proposal.present),
                nearby_names=[],
            )
            self._events.append(event)
            beat_events.append(event)
            for update in observed_completions(state, event):
                self._settle_goal(update)
            for line in lines:
                if line.visibility != "private" or line.addressee is None:
                    continue
                private = WorldEvent(
                    start=state.clock,
                    end=None,
                    step=label,
                    kind="speech",
                    lines=[line],
                    owner_name=line.speaker,
                    intention="",
                    result=line.text,
                    prose=None,
                    effects=[],
                    speakers=[],
                    location_id=proposal.location_id,
                    influenced_names=[line.addressee],
                    visibility="private",
                    propagation="normal",
                    goal_node=None,
                    present_names=[line.speaker, line.addressee],
                    nearby_names=[],
                )
                self._events.append(private)
                beat_events.append(private)
                for update in observed_completions(state, private):
                    self._settle_goal(update)
            self._log.info(
                "[叙事者] 叙事落定 location=%s duration=%d\n%s",
                proposal.location_id,
                time_passed,
                event.prose,
            )
        _ = self._append_arrivals(locations_before, label)
        acted_at = state.clock
        if not beat_events:
            return [], acted_at
        state.clock = next_boundary(state)
        return beat_events, acted_at

    async def _prepare_scene(
        self, location_id: str, actors: list[CharacterState]
    ) -> SceneProposal | None:
        """为单个场景生成完整提案；此处只读冻结状态，不改动真实世界状态与事件顺序。"""
        state = self._state
        present = tuple(sorted(c.name for c in state.characters_at(location_id)))
        declared_names: set[str] = set()
        declarations: list[IntentionEntry] = []
        rethinkers = [c for c in actors if self._needs_rethink(c)]
        fresh, legislation = await self._gather_declarations(rethinkers)
        declarations.extend(fresh)
        declared_names.update(entry.name for entry in fresh)
        self._carry_standing(actors, declared_names, declarations)
        if not declarations:
            return None
        declarations.sort(key=lambda entry: entry.name)
        neighbors = frozenset(state.locations[location_id].neighbors)
        history = self._events.scene_history(location_id, neighbors, present_names=present)
        bundle = IntentionBundle(location_id, declarations, history)
        result = await self._pipeline.run(state, bundle)
        ordered = [change for name in sorted(legislation) for change in legislation[name]]
        return SceneProposal(
            location_id=location_id,
            bundle=bundle,
            present=present,
            declared_names=tuple(sorted(declared_names)),
            legislation=tuple(ordered),
            result=result,
        )

    async def _revise_rejected(
        self, proposals: list[SceneProposal], state: WorldState
    ) -> list[SceneProposal]:
        """若物理变更被准入拒绝，按场景最多修订一次；仍失败则中止整拍。"""
        rejected = self._collect_rejections(state, proposals)
        if not rejected:
            return proposals
        revised: list[SceneProposal] = []
        for proposal in proposals:
            reasons = rejected.get(proposal.location_id)
            if not reasons:
                revised.append(proposal)
                continue
            self._log.warning(
                "[引擎] 场景变更被拒，交付重写 location=%s reasons=%s",
                proposal.location_id,
                "；".join(reasons),
            )
            result = await self._pipeline.run(
                state, proposal.bundle, rejection=(proposal.result, reasons)
            )
            revised.append(replace(proposal, result=result))
        remaining = self._collect_rejections(state, revised)
        if remaining:
            details = "；".join(
                f"{loc}: {'；'.join(messages)}" for loc, messages in sorted(remaining.items())
            )
            msg = f"重写后变更仍未能通过准入校验：{details}"
            stage = "裁决者"
            raise EngineAbortedError(stage, msg)
        return revised

    def _collect_rejections(
        self, state: WorldState, proposals: Sequence[SceneProposal]
    ) -> dict[str, list[str]]:
        """在候选副本上按确定顺序预演全部变更，返回按场景归类的物理准入拒绝。"""
        candidate = state.model_copy(deep=True)
        rejected: dict[str, list[str]] = {}
        touched_items: dict[str, str] = {}
        for proposal in proposals:
            scene_chars = {c.name for c in state.characters_at(proposal.location_id)}
            scene_items = {i.name for i in state.items_at(proposal.location_id)}
            rejected[proposal.location_id] = proposal.errors(state, scene_chars)
            for change in proposal.result.changes:
                if (
                    isinstance(change, (SpawnItem, RemoveItem))
                    and not state.policies.item_lifecycle
                ):
                    rejected[proposal.location_id].append("本剧本禁止增删物品。")
                    continue
                scope_error = self._scope_violation(
                    state, proposal.location_id, change, scene_chars, scene_items
                )
                if scope_error is not None:
                    rejected[proposal.location_id].append(scope_error)
                    continue
                item_key = self._item_change_key(candidate, change)
                if item_key is not None and item_key in touched_items:
                    rejected[proposal.location_id].append(f"物品「{item_key}」在本拍被重复处置")
                    continue
                outcome = candidate.apply_change(change)
                if isinstance(outcome, Rejected):
                    rejected[proposal.location_id].append(
                        f"变更被拒绝（{outcome.reason}）：{outcome.summary}"
                    )
                    continue
                if item_key is not None:
                    touched_items[item_key] = proposal.location_id
                if isinstance(change, SpawnItem) and change.name in candidate.items:
                    scene_items.add(change.name)
        return {loc: reasons for loc, reasons in rejected.items() if reasons}

    @staticmethod
    def _scope_violation(  # noqa: C901, PLR0911, PLR0912 — 逐类校验裁决变更主体归属
        state: WorldState,
        location_id: str,
        change: StateChange,
        scene_chars: set[str],
        scene_items: set[str],
    ) -> str | None:
        """校验裁决变更的主体属于提案所在场景，禁止隔空操作他场人物或物品。"""
        match change:
            case DepartSubject(subject=subject):
                exits = [
                    loc.id for loc in state.locations.values() if loc.attributes.get("出口") == "是"
                ]
                if exits and location_id not in exits:
                    return f"只能在出口离场，请先用 move 到达出口：{exits}"
                character = state.resolve_character(subject)
                if character is None or character.name not in scene_chars:
                    return f"离场主体不在本场：{subject}"
            case MoveSubject(container=str(box)) if box not in scene_items:
                return f"容器不在本场：{box}"
            case MoveSubject(holder=str(person)) if person not in scene_chars:
                return f"无法跨场交给{person}"
            case MoveSubject(subject=subject):
                character = state.resolve_character(subject)
                if character is not None:
                    if character.name not in scene_chars:
                        return f"移动角色不在本场：{subject}"
                    return None
                item = state.resolve_item(subject)
                if item is not None and item.name not in scene_items:
                    return f"移动物品不在本场：{subject}"
            case SetAttribute(attribute="出口"):
                return "剧本出口不能修改。"
            case SetAttribute(subject=subject):
                character = state.resolve_character(subject)
                if character is not None:
                    return None if character.name in scene_chars else f"修改角色不在本场：{subject}"
                item = state.resolve_item(subject)
                if item is not None:
                    return None if item.name in scene_items else f"修改物品不在本场：{subject}"
                location = state.resolve_location_ref(subject)
                if location is not None and location.id != location_id:
                    return f"修改了非本场地点：{subject}"
            case RemoveItem(subject=subject):
                item = state.resolve_item(subject)
                if item is not None and item.name not in scene_items:
                    return f"移除物品不在本场：{subject}"
            case SpawnItem(location_id=target):
                location = state.resolve_location_ref(target)
                if location is not None and location.id != location_id:
                    return f"在本场之外生成物品：{target}"
            case _:
                return None
        return None

    @staticmethod
    def _item_change_key(state: WorldState, change: StateChange) -> str | None:
        """返回一次物品处置变更涉及的物品名；角色移动或非物品变更返回 None。"""
        match change:
            case MoveSubject(subject=subject):
                if state.resolve_character(subject) is not None:
                    return None
                item = state.resolve_item(subject)
                return item.name if item is not None else None
            case RemoveItem(subject=subject):
                item = state.resolve_item(subject)
                return item.name if item is not None else subject
            case SpawnItem(name=name):
                return name
            case _:
                return None

    def _append_arrivals(self, locations_before: dict[str, str], label: int) -> list[WorldEvent]:
        """为本拍跨场移动的角色在目的场景追加简短到达事件，本拍生效、下一拍可见。"""
        state = self._state
        events: list[WorldEvent] = []
        for name in sorted(locations_before):
            character = state.characters.get(name)
            if character is None or not character.is_present:
                continue
            old_location = locations_before[name]
            if character.location_id == old_location:
                continue
            origin = state.locations.get(old_location) or state.retired_locations.get(old_location)
            destination = state.locations[character.location_id]
            origin_name = origin.name if origin is not None else old_location
            text = f"{name}从{origin_name}来到{destination.name}。"
            witnesses = sorted({c.name for c in state.characters_at(character.location_id)})
            event = WorldEvent(
                start=state.clock,
                end=None,
                step=label,
                kind="action",
                owner_name=name,
                intention=f"{name}前往{destination.name}",
                result=text,
                prose=None,
                effects=[],
                lines=[],
                speakers=[],
                location_id=character.location_id,
                influenced_names=[name],
                visibility="public",
                propagation="normal",
                goal_node=None,
                present_names=witnesses,
                nearby_names=[],
            )
            self._events.append(event)
            events.append(event)
            self._rethink.update(witnesses)
            self._log.info("[引擎] 到达事件落账 name=%s location=%s", name, destination.id)
        return events

    def _carry_standing(
        self,
        actors: Sequence[CharacterState],
        declared_names: set[str],
        declarations: list[IntentionEntry],
    ) -> None:
        """为无需重想的角色沿用既有打算；刚进入等待的角色直接跳过。"""
        state = self._state
        for character in actors:
            if character.name in declared_names:
                continue
            if character.waiting is not None:
                # 本拍刚进入等待状态的角色，其 next_free 已设为等待截止时间，不能被覆盖。
                continue
            standing = character.standing
            if standing is None:
                msg = f"{character.name} 既没有行动打算，也没有进入等待"
                stage = "引擎"
                raise EngineAbortedError(stage, msg)
            declarations.append(
                IntentionEntry(
                    character.name, standing.text, carried_for=state.clock - standing.born
                )
            )
            declared_names.add(character.name)

    async def _deliberate(
        self,
        state: WorldState,
        character: CharacterState,
        context: CharacterContext,
        directive: str | None = None,
    ) -> DeliberationOutput:
        """调用模型生成角色想法：若出现出戏、复读旧意图或漏填必答目标，各给一次重试机会。

        ``directive`` 是导演在上一拍下发的纠偏提示，会在本次生成与重试时一并注入提示词。
        """
        try:
            deliberation = await self._llm.complete(
                deliberation_messages(state, context, director_directive=directive),
                DeliberationOutput,
            )
            if _is_meta_thought(deliberation.thoughts):
                self._log.warning("[引擎] 角色想法出戏，纠偏重试一次 name=%s", character.name)
                deliberation = await self._llm.complete(
                    deliberation_messages(
                        state, context, refused=deliberation.thoughts, director_directive=directive
                    ),
                    DeliberationOutput,
                )
                if _is_meta_thought(deliberation.thoughts):
                    # 重试后若仍带出戏字眼，不再强行中断，记录告警后按现有内容继续。
                    self._log.warning(
                        "[思考者] 角色想法重试仍出戏，按现有内容继续 name=%s", character.name
                    )
            standing = character.standing
            if standing is not None and deliberation.intention == standing.text:
                # 若新生成的意图与正在执行的旧打算一字不差，要求模型换一个具体推进动作重试一次。
                self._log.warning("[引擎] 意图复读，纠偏重想 name=%s", character.name)
                deliberation = await self._llm.complete(
                    deliberation_messages(
                        state,
                        context,
                        repeat_refused=standing.text,
                        director_directive=directive,
                    ),
                    DeliberationOutput,
                )
            mandate = legislative_mandate(character)
            if mandate is not None and not mandate_satisfied(mandate, deliberation):
                self._log.warning(
                    "[思考者] 角色立法必答缺失，定向重试一次 name=%s mandate=%s",
                    character.name,
                    mandate,
                )
                deliberation = await self._llm.complete(
                    deliberation_messages(
                        state, context, mandate_refusal=mandate, director_directive=directive
                    ),
                    DeliberationOutput,
                )
                if not mandate_satisfied(mandate, deliberation):
                    msg = f"{character.name} 定向重试后仍未补齐目标：{mandate}"
                    stage = "思考者"
                    raise EngineAbortedError(stage, msg)
            self._log.info(
                "[思考者] 角色想法生成 name=%s\n%s", character.name, deliberation.thoughts
            )
            self._log.info(
                "[思考者] 角色意图生成 name=%s\n%s", character.name, deliberation.intention
            )
        except LLMFormatError as err:
            msg = f"{character.name} 意图生成失败：{err}"
            stage = "思考者"
            raise EngineAbortedError(stage, msg) from err
        return deliberation

    async def _gather_declarations(
        self, rethinkers: Sequence[CharacterState]
    ) -> tuple[list[IntentionEntry], dict[str, list[GoalChange]]]:
        """为需要重想的角色并行生成新想法与行动打算；延续既有打算的角色不在此列。

        若角色需要确立新主线或拆分初始子目标，会在生成时一并检查并暂存为状态变更，
        待场景叙事完成后统一提交结算。导演下发的纠偏提示在本次生成时即被消费。
        """
        state = self._state
        declarations: list[IntentionEntry] = []
        legislation: dict[str, list[GoalChange]] = {}

        async def generate(character: CharacterState) -> None:
            context = perceive_context(self._events, state, character)
            directive = character.directive
            character.directive = None
            deliberation = await self._deliberate(state, character, context, directive)
            stash_legislation(legislation, character, deliberation)
            entry = settle_declaration(state, character, deliberation, self._log)
            if entry is not None:
                declarations.append(entry)

        try:
            async with anyio.create_task_group() as tg:
                for character in rethinkers:
                    if character.name in self._player_intentions:
                        injected = self._player_intentions.pop(character.name)
                        # 玩家注入的意图直接接管本拍行动，同时清空此前导演下发的纠偏提示。
                        character.directive = None
                        character.standing = StandingIntention(
                            text=injected,
                            targets=[],
                            born=state.clock,
                            horizon=Minutes(state.clock + _PLAYER_HORIZON_MINUTES),
                            from_player=True,
                        )
                        declarations.append(IntentionEntry(character.name, injected))
                    else:
                        _ = tg.start_soon(generate, character)
        except ExceptionGroup as group:
            raise first_error(group) from group
        for character in rethinkers:
            self._rethink.discard(character.name)
        return declarations, legislation

    def _apply_changes(self, changes: Sequence[SceneChange]) -> list[StateChange]:
        """依次校验并应用一批状态变更，触发相应的目标里程碑并记录日志。"""
        state = self._state
        effects: list[StateChange] = []
        for change in changes:
            applied = state.apply_change(change)
            self._log_outcome(applied)
            if isinstance(applied, Rejected):
                continue
            self._drop_retired_intention(change)
            if isinstance(change, SetAttribute) and change.attribute.startswith("私密/"):
                continue
            if isinstance(change, SpawnItem):
                public = {k: v for k, v in change.attributes.items() if not k.startswith("私密/")}
                effects.append(change.model_copy(update={"attributes": public}))
            elif isinstance(change, DepartSubject):
                effects.append(change.model_copy(update={"destination_note": None}))
            else:
                effects.append(change)
        return effects

    def _log_outcome(self, outcome: Applied | Rejected) -> None:
        """记录状态变更的准入结果：被拒绝时打 warning，成功生效时打 info。"""
        match outcome:
            case Rejected(summary=summary, reason=reason):
                self._log.warning("[引擎] 状态变更被拒绝 summary=%s reason=%s", summary, reason)
            case Applied(summary=summary):
                self._log.info("[引擎] 变更落账 summary=%s", summary)

    def _settle_goal(self, change: GoalChange) -> None:
        applied, milestones = settle_goal_change(self._state, change, Minutes(self._state.clock))
        self._log_outcome(applied)
        if isinstance(applied, Rejected):
            return
        for milestone in milestones:
            self._events.append(milestone)
            self._log.info(
                "[引擎] 目标里程碑 name=%s node=%s\n%s",
                milestone.owner_name,
                milestone.goal_node,
                milestone.result,
            )

    def _persist(self, *, failure: BaseException | None = None) -> bool:
        if self._store is None:
            return False
        self._store.persist_state(self._state)
        try:
            meta = self._store.load_meta()
            if meta.steps != self._state.step:
                self._store.save_meta(meta.model_copy(update={"steps": self._state.step}))
        except OSError, ValidationError, StoreError:
            # 元信息更新失败不阻塞主流程，世界状态与事件流文件才是核心存档数据。
            self._log.warning("[引擎] 存档 meta 更新失败，已跳过", exc_info=True)
        _ = self._store.flush_events(self._events)
        if failure is None:
            self._store.clear_failure()
        else:
            self._store.write_failure(failure, step=self._state.step, clock=self._state.clock)
        suffix = "" if failure is None else f"（失败：{type(failure).__name__}）"
        self._store.commit(f"step {self._state.step} {self._state.format_clock()}{suffix}")
        self._persisted_step = self._state.step
        return True
