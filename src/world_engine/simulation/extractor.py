"""Phase 3 状态提取器：对照当前状态快照，从叙事正文中提取结构化的状态变更与耗时。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from world_engine.errors import EngineAbortedError
from world_engine.llm import LLMClient, LLMFormatError
from world_engine.prompts import changes_menu
from world_engine.simulation.models import ExtractOutput

if TYPE_CHECKING:
    from world_engine.state import WorldState


_RULES = (
    "规则：\n"
    "- `time_passed_minutes` 根据叙事中实际发生的情节估算：几句简短对话约 1-2 分钟，"
    "等一道菜上齐约 5-10 分钟，静默或等待则按正文中交代的时间跨度计算。\n"
    "- 除非正文明确写到跨越大段时间（如离场赶路、过夜或长途跋涉），"
    "否则耗时一律按分钟如实估算，不要夸大。\n"
    "- 正文中明确发生的物理变化（如位置转移、物品交接、状态改变）必须输出对应的 `change`。\n"
    "- 仅仅在对话或心理活动里提及、但并未实际发生的事，不要输出 `change`。\n"
    "- `update_goal` 的 `node` 必须与状态快照中的目标树节点名称完全一致"
    "（填 `main` 或就绪子目标 ID）。\n"
    "- 状态快照中标注「目标受保护」的角色，不得提交 status 为 failed/suspended 的 "
    "`update_goal`；其进行中的主线也不能用 `set_mainline` 替换。\n"
    "- 只输出正文中确有实据的变更；如果没有任何状态变化，`changes` 可为空列表 `[]`。"
)


def _attrs_text(attributes: dict[str, str]) -> str:
    """将属性字典格式化为以分号分隔的键值对字符串，为空时返回「无」。"""
    return "；".join(f"{k}={v}" for k, v in attributes.items()) or "无"


def _snapshot_text(state: WorldState) -> str:
    """生成当前状态快照文本，包含角色位置与属性、目标树摘要、物品归属以及当前时间。"""
    lines = [f"### 状态快照（当前时刻 {state.format_clock()}）", "#### 角色"]
    for character in state.characters.values():
        attrs = _attrs_text(character.attributes)
        lines.append(f"- {character.name}：位于 {character.location_id}，属性：{attrs}")
        guard = "（目标受保护：不可失败/搁置）" if character.goal_invincible else ""
        lines.append(f"  - 主线 main：{character.goal_tree.main.text}{guard}")
        lines.extend(f"  - 就绪子目标 {sub.id}：{sub.text}" for sub in character.goal_tree.ready())
    lines.append("#### 物品")
    for item in state.items.values():
        holder = item.holder if item.holder is not None else "无人持有"
        attrs = _attrs_text(item.attributes)
        lines.append(f"- {item.name}：位于 {item.location_id}，持有者 {holder}，属性：{attrs}")
    return "\n".join(lines)


class StateExtractor:
    """状态提取器：结合状态快照与叙事正文，提取经过 schema 校验的结构化变更。"""

    def __init__(self, llm: LLMClient) -> None:
        """注入 LLM 客户端实例。"""
        self._llm: LLMClient = llm

    async def extract(self, state: WorldState, narrative: str) -> ExtractOutput:
        """从叙事正文中提取耗时、状态变更与目标进展；失败时抛出``EngineAbortedError``终止本局。"""
        system = "\n\n".join(
            [
                "你是世界模拟的状态提取器：请对照状态快照，从叙事文本中提取结构化的状态变更与目标进展。",
                f"请只输出单个 JSON 对象。\n\n#### 可提交的变更菜单\n{changes_menu(state)}",
                _RULES,
            ]
        )
        user = f"{_snapshot_text(state)}\n\n#### 叙事文本\n{narrative}"
        try:
            return await self._llm.complete([("system", system), ("user", user)], ExtractOutput)
        except LLMFormatError as err:
            msg = f"状态提取失败：{err}"
            stage = "提取官"
            raise EngineAbortedError(stage, msg) from err
