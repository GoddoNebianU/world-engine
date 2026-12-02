"""场景模拟管线：在叙事生成成功后并行发起合规审校与状态提取，若审校未通过则触发一次重写与复审。

任何阶段失败或重写后仍未过审都会抛出``EngineAbortedError``终止本局；本模块不直接修改世界状态
或写入事件，最终状态变更由引擎层统一结算。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import anyio

from world_engine.errors import EngineAbortedError, first_error
from world_engine.simulation.extractor import StateExtractor
from world_engine.simulation.intentions import IntentionCollector
from world_engine.simulation.narrator import Narrator
from world_engine.simulation.reviewer import NarrativeReviewer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from world_engine.llm import LLMClient
    from world_engine.schemas import StateChange
    from world_engine.simulation.intentions import (
        IntentionBundle,
        _IntentDeclaration,  # pyright: ignore[reportPrivateUsage]
    )
    from world_engine.simulation.models import ExtractOutput, ReviewVerdict
    from world_engine.state import WorldState


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """单次场景模拟管线的完整输出：叙事正文、经过时长及提取出的状态变更。"""

    narrative: str
    time_passed_minutes: int = 0
    changes: list[StateChange] = field(default_factory=list)


class SimulationPipeline:
    """场景模拟管线：先生成叙事，再并行执行审校与状态提取；若审校未通过，则附带违规清单重写一次并复审。"""

    def __init__(self, llm: LLMClient) -> None:
        """注入 LLM 客户端，初始化叙事器、状态提取器与审校器。"""
        self._narrator: Narrator = Narrator(llm)
        self._extractor: StateExtractor = StateExtractor(llm)
        self._reviewer: NarrativeReviewer = NarrativeReviewer(llm)

    @staticmethod
    def collect_intents(
        state: WorldState, scene_id: str, declarations: Sequence[_IntentDeclaration]
    ) -> IntentionBundle:
        """汇总当前场景内的角色行动意图与待发生事件。"""
        return IntentionCollector.collect_intents(state, scene_id, declarations)

    async def run(self, state: WorldState, bundle: IntentionBundle) -> SimulationResult:
        """运行模拟管线；任一阶段失败或重写后仍未过审时抛出``EngineAbortedError``。"""
        simulated = await self._narrator.narrate(state, bundle)
        narrative = simulated.narrative
        # 用列表收集并发协程的返回值，以保留完整的可空联合类型。
        reviews: list[ReviewVerdict] = []
        extractions: list[ExtractOutput] = []

        async def run_review() -> None:
            reviews.append(await self._reviewer.review(state, bundle, narrative))

        async def run_extract() -> None:
            extractions.append(await self._extractor.extract(state, narrative))

        # 并行发起审校与状态提取，在初稿合规时无需额外等待提取完成。
        try:
            async with anyio.create_task_group() as tg:
                _ = tg.start_soon(run_review)
                _ = tg.start_soon(run_extract)
        except ExceptionGroup as group:
            raise first_error(group) from group
        verdict = reviews[0]
        extraction = extractions[0]
        if not verdict.clean:
            rewritten = await self._narrator.rewrite(state, bundle, narrative, verdict.violations)
            narrative = rewritten.narrative
            recheck = await self._reviewer.review(state, bundle, narrative)
            if not recheck.clean:
                msg = f"场景 {bundle.scene_id} 重写后仍未通过审校：{'；'.join(recheck.violations)}"
                stage = "审校官"
                raise EngineAbortedError(stage, msg)
            # 重写稿通过审校后，丢弃针对初稿的提取结果，对重写稿重新提取状态变更。
            extraction = await self._extractor.extract(state, narrative)
        return SimulationResult(
            narrative=narrative,
            time_passed_minutes=extraction.time_passed_minutes,
            changes=extraction.changes,
        )
