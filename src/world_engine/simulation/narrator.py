"""Phase 2 叙事合成：将单个场景内各角色的行动意图编织成一段完整的故事正文。

叙事提示词在本模块内完成组装：核心叙事规则位于 corpus/roles/narrator.md，角色关系与意图清单在
此拼接，通用段落（静态前缀、场景、事件、公开角色资料）从 prompts 模块引入。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from world_engine.corpus import render
from world_engine.errors import EngineAbortedError
from world_engine.llm import LLMClient, LLMFormatError
from world_engine.prompts import (
    events_text,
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
    from world_engine.simulation.intentions import CharacterIntent, IntentionBundle, PendingEvent
    from world_engine.state import WorldState

# 当现场人数不超过该阈值且未配置留场原因时，提示模型通过环境细节交代为何现场没有闲杂人等。
_SPARSE_PRESENCE_MAX: int = 2


class Narrator:
    """Phase 2 叙事器：通过单次 LLM 调用生成包含对话与心理描写的完整场景叙事。"""

    def __init__(self, llm: LLMClient) -> None:
        """注入 LLM 客户端实例。"""
        self._llm: LLMClient = llm

    async def narrate(
        self,
        state: WorldState,
        bundle: IntentionBundle,
        recent_events: Sequence[WorldEvent] = (),
    ) -> SimulateOutput:
        """生成当前场景的叙事正文；调用失败时抛出``EngineAbortedError``终止本局。

        SimulateOutput.narrative 要求不少于 500 字，因此用异常表示生成失败。
        叙事提示词只提供当前场景的公开信息、在场意图、人物关系与近期事件，不包含角色私密记忆、
        目标树或导演剧情简报。
        """
        messages = _narrate_messages(state, bundle, recent_events)
        try:
            return await self._llm.complete(messages, SimulateOutput)
        except LLMFormatError as err:
            msg = f"场景 {bundle.scene_id} 叙事合成失败：{err}"
            stage = "叙事者"
            raise EngineAbortedError(stage, msg) from err

    async def rewrite(
        self,
        state: WorldState,
        bundle: IntentionBundle,
        narrative: str,
        violations: Sequence[str],
    ) -> SimulateOutput:
        """根据审校指出的违规清单重写叙事正文；失败时抛出``EngineAbortedError``终止本局。"""
        messages = _rewrite_messages(state, bundle, narrative, violations)
        try:
            return await self._llm.complete(messages, SimulateOutput)
        except LLMFormatError as err:
            msg = f"场景 {bundle.scene_id} 叙事重写失败：{err}"
            stage = "叙事者"
            raise EngineAbortedError(stage, msg) from err


def _narrate_messages(
    state: WorldState, bundle: IntentionBundle, recent_events: Sequence[WorldEvent]
) -> Messages:
    """组装叙事合成的 system 与 user 消息。"""
    scene_id = bundle.scene_id
    location = state.locations[scene_id]
    present = state.characters_at(scene_id)
    relations = _relations_text(state, [c.name for c in present])
    system = render("roles/narrator.md", preamble=stable_preamble(state))
    user = f"""### 本场景：{location.name}（地点id: {location.id}）
在场角色与物品：
{scene_text(state, scene_id)}{_hold_text(state, scene_id)}{_presence_note(state, scene_id)}

### 在场角色公开信息
{public_characters_text(state, present)}{relations}
### 剧本地点清单（角色去向与镜头范围仅限于此，背景性提及地名不受限制）
{_locations_text(state)}
### 各角色意图（本节拍同时进行）
{_intents_text(bundle.character_intents)}

### 环境事件（将在此间发生）
{_pending_events_text(state, bundle.pending_events)}

### 最近事件
{events_text(state, recent_events, loud_from=frozenset(location.neighbors))}

{time_tail(state)}"""
    return [("system", system), ("user", user)]


def _rewrite_messages(
    state: WorldState, bundle: IntentionBundle, narrative: str, violations: Sequence[str]
) -> Messages:
    """在原叙事提示词基础上附加上一稿正文与违规清单，要求模型逐条修正并重写。"""
    base = _narrate_messages(state, bundle, ())
    system, base_user = base[0][1], base[1][1]
    violation_lines = "\n".join(f"- {violation}" for violation in violations)
    user = f"""{base_user}

### 上一稿（已被审校否决）
{narrative}

### 上一稿违规清单
{violation_lines}

### 重写要求
请对照违规清单逐条修正，重新写出整段叙事：把违规出场的名单外人物、超出剧本地点清单的去向和越界描写全部删改干净；前往清单内地点的正常转场不算违规，无需删除；涉及方位、历史、传闻或领地归属等背景性地理表述也不算违规，可以保留；其余合规的情节请尽量保留，并继续遵守前文的所有叙事要求，输出一段篇幅相当的完整叙事正文。"""
    return [("system", system), ("user", user)]


def _locations_text(state: WorldState) -> str:
    """列出剧本中的所有合法地点（ID 与名称）。"""
    return "\n".join(f"- {loc.id}：{loc.name}" for loc in state.locations.values())


def _hold_text(state: WorldState, location_id: str) -> str:
    """如果当前场景设有「留场原因」属性，则注入提示词，说明角色暂时不能离开的现实原由。"""
    hold = state.locations[location_id].attributes.get(HOLD_ATTRIBUTE)
    if not hold:
        return ""
    return (
        f"\n### 留场情形（现实约束）\n{hold}\n"
        "在场人物眼下有无法立刻离开的现实原因，请围绕这一处境展开互动、周旋或把话谈透。"
    )


def _presence_note(state: WorldState, location_id: str) -> str:
    """当场景内人数较少且未设置留场原因时，提醒模型用环境细节自然交代为何现场冷清。"""
    if state.locations[location_id].attributes.get(HOLD_ATTRIBUTE):
        return ""
    if len(state.characters_at(location_id)) > _SPARSE_PRESENCE_MAX:
        return ""
    return (
        "\n### 现场空旷的交代\n如果场面显得冷清，请顺带用环境细节自然交代（例如已经打烊、"
        "清场或过了末班点），不要添写店员、路人或其他客人。"
    )


def _relations_text(state: WorldState, present: Sequence[str]) -> str:
    """生成在场角色的人物关系段落；若无相关关系配置则省略。"""
    lines = [f"- {name}：{state.relations[name]}" for name in present if name in state.relations]
    if not lines:
        return ""
    return "\n### 角色关系（影响措辞与权力距离）\n" + "\n".join(lines) + "\n"


def _intents_text(intents: Sequence[CharacterIntent]) -> str:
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


def _pending_events_text(state: WorldState, pending: Sequence[PendingEvent]) -> str:
    """格式化即将发生的环境事件，优先显示地点名称。"""
    if not pending:
        return "（无）"
    lines: list[str] = []
    for event in pending:
        location = state.locations.get(event.location_id)
        place = location.name if location is not None else event.location_id
        lines.append(f"- [{place}] {event.text}")
    return "\n".join(lines)
