"""Phase 2.5 叙事审校：按照封闭世界规则核查生成的场景叙事是否合规。

本模块只负责合规检查，不直接修改正文；若发现违规，由管线层调用 Narrator.rewrite 重写后再行复审。
如果审校调用本身失败，则抛出``EngineAbortedError``终止本局。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from world_engine.corpus import render
from world_engine.errors import EngineAbortedError
from world_engine.llm import LLMClient, LLMFormatError, register_low_effort
from world_engine.prompts import present_text, stable_preamble
from world_engine.simulation.models import ReviewVerdict

if TYPE_CHECKING:
    from collections.abc import Sequence

    from world_engine.llm import Messages
    from world_engine.simulation.intentions import CharacterIntent, IntentionBundle
    from world_engine.state import WorldState

# 审校属于规则核对任务，注册为低思考档位以降低延迟。
register_low_effort(ReviewVerdict)


class NarrativeReviewer:
    """叙事审校器：核查叙事正文是否出现名单外人物或清单外场景。"""

    def __init__(self, llm: LLMClient) -> None:
        """注入 LLM 客户端实例。"""
        self._llm: LLMClient = llm

    async def review(
        self, state: WorldState, bundle: IntentionBundle, narrative: str
    ) -> ReviewVerdict:
        """核查叙事是否合规；调用失败时抛出``EngineAbortedError``终止本局。"""
        try:
            return await self._llm.complete(
                _review_messages(state, bundle, narrative), ReviewVerdict
            )
        except LLMFormatError as err:
            msg = f"场景 {bundle.scene_id} 审校失败：{err}"
            stage = "审校官"
            raise EngineAbortedError(stage, msg) from err


def _review_messages(state: WorldState, bundle: IntentionBundle, narrative: str) -> Messages:
    """组装审校提示词，提供剧本地点清单、在场角色名单与待审正文。"""
    scene = state.locations[bundle.scene_id]
    present = present_text(state, bundle.scene_id)
    system = render("roles/reviewer.md", preamble=stable_preamble(state))
    user = f"""### 本场景：{scene.name}（地点id: {scene.id}）★当前场景

### 剧本地点清单（★=本场景；场景转移与镜头只限于此，背景性提及地名合法）
{_marked_locations_text(state, bundle.scene_id)}

### 在场角色名单（登场、对话与动作描写只限于此）
{present}

### 本拍各角色宣言（背景参照，不是判罚对象）
{_intents_text(bundle.character_intents)}

### 待审叙事全文
{narrative}"""
    return [("system", system), ("user", user)]


def _marked_locations_text(state: WorldState, scene_id: str) -> str:
    """列出所有合法地点，并用星号标出当前所在场景。"""
    return "\n".join(
        ("- ★ " if loc.id == scene_id else "- ") + f"{loc.id}：{loc.name}"
        for loc in state.locations.values()
    )


def _intents_text(intents: Sequence[CharacterIntent]) -> str:
    """格式化本回合各角色的行动意图列表，无人行动时返回「（无）」。"""
    if not intents:
        return "（无）"
    return "\n".join(f"- {intent.name}：{intent.intention}" for intent in intents)
