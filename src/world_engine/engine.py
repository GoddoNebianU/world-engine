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
from typing import TYPE_CHECKING

import anyio
from pydantic import ValidationError

from world_engine.director import settle_goal_change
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
    next_boundary,
    wake_due_waiters,
    wake_matching_waiters,
)
from world_engine.schemas import (
    AddSubGoal,
    DeliberationOutput,
    MoveSubject,
    Propagation,
    RemoveItem,
    RetireCharacter,
    RetireLocation,
    ScheduleEvent,
    SetAttribute,
    SetMainline,
    SpawnCharacter,
    SpawnItem,
    SpawnLocation,
    StateChange,
    SubGoal,
    UpdateGoal,
    WorldPolicies,
)
from world_engine.simulation import SimulationPipeline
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
    from world_engine.schemas import CharacterCard, LocationCard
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


# 单拍叙事消耗时长的上限（分钟）：防止提取器虚报过长时间导致角色长时间掉出循环。
_MAX_BEAT_MINUTES: int = 120


def _clamp_time_passed(minutes: int, log: logging.Logger) -> int:
    """限制提取出的时长在合理范围内：最少推进 1 分钟避免原地卡死，最多不超过单拍上限。"""
    clamped = min(max(minutes, 1), _MAX_BEAT_MINUTES)
    if minutes > _MAX_BEAT_MINUTES:
        log.warning("[引擎] 提取时长超界截断 raw=%d clamp=%d", minutes, clamped)
    return clamped


# 玩家手动注入意图的默认持续时间（分钟）。
_PLAYER_HORIZON_MINUTES: int = 15


def _change_subject(change: StateChange) -> str:
    match change:
        case (
            SetAttribute()
            | MoveSubject()
            | UpdateGoal()
            | AddSubGoal()
            | SetMainline()
            | RemoveItem()
            | RetireCharacter()
            | RetireLocation()
        ):
            return change.subject
        case SpawnItem():
            return change.name
        case SpawnCharacter():
            return change.card.name
        case SpawnLocation():
            return change.card.id
        case ScheduleEvent():
            return change.location_id


def _arbiter_allowed(change: StateChange, policies: WorldPolicies) -> bool:
    """检查提取器提交的变更是否符合世界策略：增删角色、地点和定时器仅限玩家与剧本操作。"""
    match change:
        case SpawnItem() | RemoveItem():
            return policies.item_lifecycle
        case SpawnCharacter() | RetireCharacter() | SpawnLocation() | RetireLocation():
            return False  # 角色名册与地图对模型封闭，不允许提取器自行增删角色或地点
        case ScheduleEvent():
            return False  # 定时器只能由剧本配置或玩家接口设定
        case _:
            return True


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
        self._cap_jam_rounds: int = 0
        self._log: logging.Logger = logging.getLogger("world_engine")
        self._persisted_step: int = self._state.step

    @classmethod
    def resume(cls, config: WorldConfig, llm: LLMClient, store: RunStore) -> Engine:
        """Rebuild an engine from a saved run."""
        engine = cls(config, llm, store)
        engine._state = store.load_state()
        engine._events = store.load_events()
        engine._persisted_step = engine._state.step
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
        if name not in self._state.characters:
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
        return outcome

    def _drop_retired_intention(self, change: StateChange) -> None:
        """角色退场时一并清除其尚未消费的玩家注入意图。"""
        if isinstance(change, RetireCharacter):
            _ = self._player_intentions.pop(change.subject, None)

    def _track_cap_jam(self) -> None:
        """当在场角色数达到上限时按轮记录告警，世界仍正常运转。"""
        maximum = self._state.limits.max_characters
        if maximum is not None and len(self._state.characters) >= maximum:
            self._cap_jam_rounds += 1
            self._log.warning("[引擎] 角色上限堵塞第 %d 轮 max=%d", self._cap_jam_rounds, maximum)
        else:
            self._cap_jam_rounds = 0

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
        """推进到下一个时间边界：触发到期定时器、唤醒等待角色，并按场景执行模拟。"""
        state = self._state
        if not state.characters:
            return
        state.clock = next_boundary(state)
        if not has_ready_actor(state) and not has_due_timer(state) and not has_due_waiter(state):
            return  # 没有就绪角色、到期定时器或到期等待者，世界时间停在当前边界
        # 到期唤醒与定时器触发都在拍首（角色表态之前）执行，避免空拍提前返回时漏掉到期检查；
        # 拍尾只负责按新产生的事件匹配唤醒等待者。
        wake_due_waiters(state, self._rethink, self._log)
        started = time.monotonic()
        label = state.step + 1
        ready = sorted(
            (
                c
                for c in state.characters.values()
                if c.next_free <= state.clock and c.waiting is None
            ),
            key=lambda c: c.name,
        )
        by_scene: dict[str, list[CharacterState]] = {}
        for character in ready:
            by_scene.setdefault(character.location_id, []).append(character)
        beat_events: list[WorldEvent] = []
        beat_start = len(self._events)  # 记录本拍开始时的事件数量，用于后续截取本拍新增事件
        beat_events.extend(fire_due_timers(state, self._events, label, self._log))

        async def run_scene(location_id: str, actors: list[CharacterState]) -> None:
            beat_events.extend(await self._run_beat(location_id, actors, label))

        try:
            async with anyio.create_task_group() as tg:
                for location_id in sorted(by_scene):
                    _ = tg.start_soon(run_scene, location_id, by_scene[location_id])
        except ExceptionGroup as group:
            raise first_error(group) from group
        # 记录场景模拟结束时的事件索引：在它之前的是定时器事件与场景叙事（含目标里程碑），
        # 在它之后的是维护阶段产生的新事件。
        scene_end = len(self._events)
        # 凡是在本轮新事件中被波及的角色，下一拍都需要重新思考。
        for event in list(self._events)[beat_start:scene_end]:
            self._rethink.update(n for n in event.influenced_names if n in state.characters)
        if not beat_events:
            return  # 本拍没有角色宣言或环境事件，直接停在这个时间边界
        acted_at = state.clock
        state.clock = next_boundary(state)
        state.step = label
        await self._maintain(state, beat_events, acted_at)
        # 导演在维护阶段下发的目标里程碑同样会触发相关角色在下一拍重新思考。
        for event in list(self._events)[scene_end:]:
            self._rethink.update(n for n in event.influenced_names if n in state.characters)
        self._track_cap_jam()
        # 扫描世界触发器：一旦命中即生成一次性环境事件，并参与随后的等待唤醒匹配。
        _ = fire_world_triggers(
            state, self._events, list(self._events)[beat_start:], label, self._log
        )
        # 扫描本拍产生的全部事件（叙事、定时器、导演里程碑、世界触发器），唤醒匹配条件的等待角色。
        wake_matching_waiters(state, self._rethink, list(self._events)[beat_start:], self._log)
        self._log.info(
            "[引擎] 节拍完成 beat=%d actions=%d clock=%s elapsed=%.1fs",
            state.step,
            len(beat_events),
            state.format_clock(),
            time.monotonic() - started,
        )

    async def _maintain(
        self, state: WorldState, beat_events: Sequence[WorldEvent], acted_at: Minutes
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
                _ = tg.start_soon(update_memories, deps, state, beat_events, acted_at)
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

    async def _run_beat(
        self, location_id: str, actors: list[CharacterState], label: int
    ) -> list[WorldEvent]:
        """执行单个场景的一拍：收集角色行动打算 -> 运行模拟管线 -> 结算状态变更并记录叙事事件。"""
        state = self._state
        present = sorted(c.name for c in state.characters_at(location_id))
        declared_names: set[str] = set()
        declarations: list[IntentionEntry] = []
        rethinkers = [c for c in actors if self._needs_rethink(c)]
        fresh, legislation = await self._gather_declarations(rethinkers)
        declarations.extend(fresh)
        declared_names.update(entry.name for entry in fresh)
        self._carry_standing(actors, declared_names, declarations)
        if not declarations:
            return []
        declarations.sort(key=lambda entry: entry.name)
        bundle = self._pipeline.collect_intents(state, location_id, declarations)
        result = await self._pipeline.run(state, bundle)
        # 先结算从叙事中提取出的状态变更，再结算角色新生成的目标变更，统一经过准入校验。
        ordered = [change for name in sorted(legislation) for change in legislation[name]]
        self._apply_changes([*result.changes, *ordered])
        # 根据本拍消耗的时长统一推进所有参与角色的下次行动时间。
        time_passed = _clamp_time_passed(result.time_passed_minutes, self._log)
        for name in declared_names:
            state.characters[name].next_free = Minutes(state.clock + time_passed)
        event = WorldEvent(
            start=state.clock,
            step=label,
            kind="narrative",
            owner_name=None,
            # 将在场角色的行动打算拼接到事件摘要中，供后续节拍紧凑引用；完整正文写入事件流。
            intention="；".join(f"{entry.name}：{entry.intention}" for entry in declarations),
            result=result.narrative,
            location_id=location_id,
            influenced_names=present,
        )
        self._events.append(event)
        self._log.info(
            "[叙事者] 叙事落定 location=%s duration=%d\n%s",
            location_id,
            time_passed,
            event.result,
        )
        return [event]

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
    ) -> tuple[list[IntentionEntry], dict[str, list[StateChange]]]:
        """为需要重想的角色并行生成新想法与行动打算；延续既有打算的角色不在此列。

        若角色需要确立新主线或拆分初始子目标，会在生成时一并检查并暂存为状态变更，
        待场景叙事完成后统一提交结算。导演下发的纠偏提示在本次生成时即被消费。
        """
        state = self._state
        declarations: list[IntentionEntry] = []
        legislation: dict[str, list[StateChange]] = {}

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

    def _apply_changes(self, changes: Sequence[StateChange]) -> None:
        """依次校验并应用一批状态变更，触发相应的目标里程碑并记录日志。"""
        state = self._state
        for change in changes:
            if not _arbiter_allowed(change, state.policies):
                self._log.warning(
                    "[引擎] 政策禁止提取提交该变更 kind=%s subject=%s",
                    change.kind,
                    _change_subject(change),
                )
                continue
            if isinstance(change, UpdateGoal | AddSubGoal | SetMainline):
                self._settle_goal(change)
                continue
            applied = state.apply_change(change)
            self._log_outcome(applied)
            if isinstance(applied, Rejected):
                continue
            self._drop_retired_intention(change)

    def _log_outcome(self, outcome: Applied | Rejected) -> None:
        """记录状态变更的准入结果：被拒绝时打 warning，成功生效时打 info。"""
        match outcome:
            case Rejected(summary=summary, reason=reason):
                self._log.warning("[引擎] 状态变更被拒绝 summary=%s reason=%s", summary, reason)
            case Applied(summary=summary):
                self._log.info("[引擎] 变更落账 summary=%s", summary)

    def _settle_goal(self, change: UpdateGoal | AddSubGoal | SetMainline) -> None:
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
