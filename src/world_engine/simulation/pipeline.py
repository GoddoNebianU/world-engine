"""生成候选裁决，实际变更由引擎按场景顺序准入。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from world_engine.errors import EngineAbortedError
from world_engine.llm import LLMClient, LLMFormatError
from world_engine.simulation.models import SceneDecision
from world_engine.simulation.narrator import Narrator, decision_messages

if TYPE_CHECKING:
    from world_engine.simulation.intentions import IntentionBundle
    from world_engine.state import WorldState


class SimulationPipeline:
    """提案和修订共用同一份现场快照，正文只读公开事实。"""

    def __init__(self, llm: LLMClient) -> None:
        """注入模型客户端。"""
        self._llm: LLMClient = llm
        self.narrator: Narrator = Narrator(llm)

    async def run(
        self,
        state: WorldState,
        bundle: IntentionBundle,
        *,
        rejection: tuple[SceneDecision, list[str]] | None = None,
    ) -> SceneDecision:
        """提交一次候选裁决，修订次数由引擎统一控制。"""
        messages = decision_messages(state, bundle)
        if rejection:
            prior, reasons = rejection
            messages.append(("assistant", prior.model_dump_json()))
            messages.append(("user", "裁决未通过，请修正后返回完整对象。\n" + "；".join(reasons)))
        try:
            return await self._llm.complete(messages, SceneDecision)
        except LLMFormatError as err:
            msg = f"场景 {bundle.scene_id} 裁决失败：{err}"
            stage = "裁决者"
            raise EngineAbortedError(stage, msg) from err
