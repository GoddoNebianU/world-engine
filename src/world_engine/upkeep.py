"""节拍结束后的维护阶段：批量整理角色记忆，并由导演评估目标进展与戏剧张力。

记忆整理与导演评估互不读取对方的输出（记忆整理只写角色记忆，导演只更新目标树、张力与行动纠偏），
提示词也不引用对方的结果，因此两路并行发起；任一路失败都会终止本局。
"""  # allow: SIZE_OK — 节拍维护流程集中编排。

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import anyio

from world_engine.director import (
    apply_director_verdict,
    enforce_exhausted_mains,
    pending_resolutions,
)
from world_engine.errors import EngineAbortedError
from world_engine.events import event_visible_to
from world_engine.llm import LLMClient, LLMFormatError
from world_engine.memory import append_notes, condense, needs_condense
from world_engine.prompts import (
    condense_messages,
    director_messages,
    memory_batch_messages,
)
from world_engine.schemas import CondenseOutput, DirectorOutput, MemoryBatchOutput

if TYPE_CHECKING:
    import logging
    from collections.abc import Sequence

    from world_engine.config import DirectorSettings, MemorySettings
    from world_engine.director import DirectorResult
    from world_engine.events import EventLog, WorldEvent
    from world_engine.state import CharacterState, Minutes, WorldState


@dataclass(frozen=True, slots=True)
class UpkeepDeps:
    """维护阶段所需的外部依赖：模型客户端、日志器以及记忆与导演配置。"""

    llm: LLMClient
    log: logging.Logger
    memory: MemorySettings
    director: DirectorSettings


async def update_memories(
    deps: UpkeepDeps, state: WorldState, step_events: Sequence[WorldEvent], t: Minutes
) -> None:
    """批量整理角色记忆：一次调用为所有感知到本拍事件的角色追加记忆，并在超出上限时触发压缩。"""
    if not step_events:
        return
    perceivers = [
        character
        for character in state.characters.values()
        if any(
            event_visible_to(
                event,
                character.name,
                character.location_id,
                viewer_neighbors=frozenset(state.locations[character.location_id].neighbors),
            )
            for event in step_events
        )
    ]
    if not perceivers:
        return
    try:
        batch = await deps.llm.complete(
            memory_batch_messages(state, perceivers, step_events), MemoryBatchOutput
        )
    except LLMFormatError as err:
        msg = f"记忆批次失败：{err}"
        stage = "记忆官"
        raise EngineAbortedError(stage, msg) from err
    notes_by_name: dict[str, list[str]] = {}
    for entry in batch.entries:
        if entry.name in notes_by_name:
            deps.log.warning("[记忆官] 记忆批次重复角色，取首次出现 name=%s", entry.name)
            continue
        notes_by_name[entry.name] = entry.notes
    over_cap: list[CharacterState] = []
    for character in perceivers:
        notes = notes_by_name.get(character.name)
        if notes is None:
            deps.log.warning("[记忆官] 记忆批次缺少感知者记录 name=%s", character.name)
            continue
        added = append_notes(character, notes, t=t)
        deps.log.info("[记忆官] 记忆更新 name=%s added=%d", character.name, added)
        if needs_condense(character, deps.memory.cap):
            over_cap.append(character)
    # 按角色并行压缩超限记忆，单个角色压缩失败不影响其他角色。
    async with anyio.create_task_group() as tg:
        for character in over_cap:
            _ = tg.start_soon(_condense, deps, character)


async def _condense(deps: UpkeepDeps, character: CharacterState) -> None:
    keep = deps.memory.condense_keep
    total = len(character.memories)
    older = character.memories[: max(0, total - keep)]
    if not older:
        return
    try:
        messages = condense_messages(older)
        condensed = await deps.llm.complete(messages, CondenseOutput)
    except LLMFormatError as err:
        msg = f"{character.name} 记忆压缩失败：{err}"
        stage = "记忆官"
        raise EngineAbortedError(stage, msg) from err
    condense(character, keep, condensed.summary)
    deps.log.info("[记忆官] 记忆压缩完成 name=%s kept=%d", character.name, keep)


async def run_director(deps: UpkeepDeps, state: WorldState, events: EventLog) -> None:
    """运行导演评估：单次调用产出目标进展判定、戏剧张力与行动纠偏；失败时终止本局。"""
    try:
        pending = pending_resolutions(state, events, every=deps.director.every)
        verdict = await deps.llm.complete(
            director_messages(state, events.recent(20), deps.director.act_above, pending),
            DirectorOutput,
        )
    except LLMFormatError as err:
        msg = f"评估失败：{err}"
        stage = "导演"
        raise EngineAbortedError(stage, msg) from err
    state.last_tension = verdict.tension
    result = apply_director_verdict(state, verdict, t=state.clock)
    _log_judgment(deps, events, result)
    _suspend_exhausted(deps, state, events)
    deps.log.info("[导演] 张力评估 tension=%d", verdict.tension)


def _suspend_exhausted(deps: UpkeepDeps, state: WorldState, events: EventLog) -> None:
    """在导演结算之后，对连续多个周期仍未处理的主线执行兜底搁置。

    若导演在本轮已经给出了完结、失败或搁置判定，则无需干预；
    只有当所有子目标均已结束而主线连续多个周期悬而未决时，才由系统自动搁置。
    """
    for milestone in enforce_exhausted_mains(
        state, events, every=deps.director.every, t=state.clock
    ):
        events.append(milestone)
        deps.log.info(
            "[引擎] 主线走死未决，机械挂起 name=%s\n%s",
            milestone.owner_name,
            milestone.result,
        )


def _log_judgment(deps: UpkeepDeps, events: EventLog, result: DirectorResult) -> None:
    """记录导演评估的各项结果，并将产生的目标里程碑追加到事件流中。"""
    for name in result.unknown_names:
        deps.log.warning("[导演] 忽略未知名称 name=%s", name)
    for name in result.rejected_goal_updates:
        deps.log.warning("[导演] 目标更新被拒绝 name=%s", name)
    for summary in result.applied_updates:
        deps.log.info("[导演] 目标落账 %s", summary)
    for summary in result.applied_corrections:
        deps.log.info("[导演] 意图纠偏下发 %s", summary)
    for milestone in result.goal_events:
        events.append(milestone)
        deps.log.info(
            "[导演] 目标里程碑 name=%s node=%s\n%s",
            milestone.owner_name,
            milestone.goal_node,
            milestone.result,
        )
