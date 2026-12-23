"""场景裁决提示词与只读的正文渲染。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from world_engine.corpus import render
from world_engine.errors import EngineAbortedError
from world_engine.llm import LLMClient, LLMFormatError
from world_engine.prompts import (
    changes_menu,
    events_text,
    locations_text,
    public_characters_text,
    scene_text,
    stable_preamble,
    time_tail,
)
from world_engine.schemas import HOLD_ATTRIBUTE
from world_engine.simulation.models import SimulateOutput

if TYPE_CHECKING:
    from collections.abc import Sequence

    from world_engine.events import WorldEvent
    from world_engine.llm import Messages
    from world_engine.prompts import IntentionEntry
    from world_engine.simulation.intentions import IntentionBundle
    from world_engine.state import WorldState


class Narrator:
    """将公开事实写成正文。"""

    def __init__(self, llm: LLMClient) -> None:
        """注入 LLM 客户端实例。"""
        self._llm: LLMClient = llm

    async def narrate(
        self, state: WorldState, bundle: IntentionBundle, facts: str
    ) -> SimulateOutput:
        """只根据已通过准入的公开记录成文。"""
        system = render("roles/narrator.md", preamble=stable_preamble(state))
        scene = state.locations[bundle.scene_id]
        user = (
            f"地点id: {scene.id}（{scene.name}）\n{time_tail(state)}\n### 已发生的公开事实\n{facts}"
        )
        try:
            return await self._llm.complete([("system", system), ("user", user)], SimulateOutput)
        except LLMFormatError as err:
            msg = f"场景 {scene.id} 叙事失败：{err}"
            stage = "叙事者"
            raise EngineAbortedError(stage, msg) from err


def _history_text(state: WorldState, scene_id: str, events: Sequence[WorldEvent]) -> str:
    """保留上一拍公开记录的结尾，邻场只显示可听见的动静。"""
    neighbors = frozenset(state.locations[scene_id].neighbors)
    return (
        "\n".join(
            event.result[-600:]
            if event.kind == "narrative" and event.location_id == scene_id
            else events_text(state, [event], loud_from=neighbors)
            for event in events
        )
        or "（无）"
    )


def decision_messages(state: WorldState, bundle: IntentionBundle) -> Messages:
    """组装裁决需要的现场资料和行动意图。"""
    scene_id = bundle.scene_id
    location = state.locations[scene_id]
    present = state.characters_at(scene_id)
    relations = _relations_text(state, [c.name for c in present])
    system = render("roles/decision.md", preamble=stable_preamble(state), menu=changes_menu(state))
    user = f"""### 本场景：{location.name}（地点id: {location.id}）
在场角色与物品：
{scene_text(state, scene_id)}{_hold_text(state, scene_id)}

### 在场角色公开信息
{public_characters_text(state, present)}{relations}
### 剧本地点清单（角色去向与镜头范围仅限于此，背景性提及地名不受限制）
{locations_text(state)}
### 各角色意图（本节拍同时进行）
{_intents_text(bundle.character_intents)}

### 已发生的事（接续结果，不要重演）
{_history_text(state, scene_id, bundle.recent_events)}

{time_tail(state)}"""
    return [("system", system), ("user", user)]


def _hold_text(state: WorldState, location_id: str) -> str:
    """如果当前场景设有「留场原因」属性，则注入提示词，说明角色暂时不能离开的现实原由。"""
    hold = state.locations[location_id].attributes.get(HOLD_ATTRIBUTE)
    if not hold:
        return ""
    return (
        f"\n### 留场情形（现实约束）\n{hold}\n"
        "在场人物眼下有无法立刻离开的现实原因，请围绕这一处境展开互动、周旋或把话谈透。"
    )


def _relations_text(state: WorldState, present: Sequence[str]) -> str:
    """生成在场角色的人物关系段落；若无相关关系配置则省略。"""
    lines = [f"- {name}：{state.relations[name]}" for name in present if name in state.relations]
    if not lines:
        return ""
    return "\n### 角色关系（影响措辞与权力距离）\n" + "\n".join(lines) + "\n"


def _intents_text(intents: Sequence[IntentionEntry]) -> str:
    """格式化在场角色的意图列表，附带其准备说出的台词。"""
    if not intents:
        return "（无）"
    lines: list[str] = []
    for intent in intents:
        line = f"- {intent.name}：{intent.intention}"
        if intent.speech is not None:
            line += f"（想说的台词：「{intent.speech}」）"
        lines.append(line)
    return "\n".join(lines)
