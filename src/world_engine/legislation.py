"""目标拆解与角色意图结算：校验角色思考时是否补齐了新主线或子目标，并将思考输出转化为本回合行动打算或等待状态。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from world_engine.prompts import IntentionEntry
from world_engine.schemas import (
    AddSubGoal,
    DeliberationOutput,
    GoalChange,
    LegislativeMandate,
    MainGoal,
    SetMainline,
    SubGoal,
)
from world_engine.state import Minutes, StandingIntention, absolutize_wait

if TYPE_CHECKING:
    import logging

    from world_engine.state import CharacterState, WorldState


def legislative_mandate(character: CharacterState) -> LegislativeMandate | None:
    """检查角色当前是否需要补齐目标：主线已结项时必须确立新主线，主线进行中但尚无子目标时必须拆解子目标。"""
    tree = character.goal_tree
    if tree.main.status != "active":
        return "mainline"
    if not tree.subs:
        return "subgoals"
    return None


def mandate_satisfied(mandate: LegislativeMandate, deliberation: DeliberationOutput) -> bool:
    """判断角色的思考输出是否已补齐所要求的目标字段。"""
    match mandate:
        case "mainline":
            return deliberation.new_mainline is not None
        case "subgoals":
            return bool(deliberation.new_subgoals)


def mint_legislation(
    name: str,
    mandate: LegislativeMandate | None,
    deliberation: DeliberationOutput,
    *,
    close_on_subgoals: bool = True,
) -> list[GoalChange]:
    """根据角色思考输出中的新主线或子目标，构造对应的目标变更对象。"""
    match mandate:
        case "mainline" if deliberation.new_mainline is not None:
            return [
                SetMainline(
                    subject=name,
                    main=MainGoal(
                        text=deliberation.new_mainline,
                        close_on_subgoals=close_on_subgoals,
                    ),
                )
            ]
        case "subgoals" if deliberation.new_subgoals:
            return [
                AddSubGoal(
                    subject=name,
                    sub=SubGoal(
                        id=f"台阶{index}",
                        text=step.text,
                        check=step.check,
                    ),
                )
                for index, step in enumerate(deliberation.new_subgoals, start=1)
            ]
        case _:
            return []


def stash_legislation(
    legislation: dict[str, list[GoalChange]],
    character: CharacterState,
    deliberation: DeliberationOutput,
) -> None:
    """生成并按角色名暂存本回合的目标变更；若无新增目标则清理该角色的暂存记录。"""
    minted = mint_legislation(
        character.name,
        legislative_mandate(character),
        deliberation,
        close_on_subgoals=character.goal_tree.main.close_on_subgoals,
    )
    if minted:
        legislation[character.name] = minted
    else:
        _ = legislation.pop(character.name, None)


def settle_declaration(
    state: WorldState,
    character: CharacterState,
    deliberation: DeliberationOutput,
    log: logging.Logger,
) -> IntentionEntry | None:
    """结算单次角色思考输出：清除旧的等待状态，落地新的等待或持续打算。"""
    present = {c.name for c in state.characters_at(character.location_id)}
    character.waiting = None
    if deliberation.wait is not None:
        wait = absolutize_wait(
            deliberation.wait,
            clock=state.clock,
            location_id=character.location_id,
            log=log,
        )
        character.waiting = wait
        character.standing = None
        character.next_free = wait.until
        log.info(
            "[引擎] 角色进入等待 name=%s until=%d kind=%s",
            character.name,
            wait.until,
            wait.kind,
        )
        return None
    character.standing = StandingIntention(
        text=deliberation.intention,
        targets=[t for t in deliberation.targets if t in present],
        born=state.clock,
        horizon=Minutes(state.clock + deliberation.horizon_minutes),
        from_player=False,
    )
    return IntentionEntry(character.name, deliberation.intention, speech=deliberation.speech)
