"""Phase 1 意图收集：将单个场景内的角色行动意图、到期定时器与待触发事件汇总为意图束。

本阶段仅做纯数据汇总，不调用 LLM，也不修改世界状态或写入事件。
触发器的触发条件需要结合产出的事件来判断，因此在汇总阶段先一并纳入，待回合结算时再由引擎判定是否触发。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from world_engine.schemas import Propagation, WaitSpec
    from world_engine.state import WorldState


class _IntentDeclaration(Protocol):
    """角色行动打算的结构协议：只要具备姓名、意图文本与可选台词属性即可传入。"""

    @property
    def name(self) -> str: ...

    @property
    def intention(self) -> str: ...

    @property
    def speech(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class CharacterIntent:
    """单个角色在当前回合的行动意图与备选台词。"""

    name: str
    intention: str
    speech: str | None = None
    wait: WaitSpec | None = None


@dataclass(frozen=True, slots=True)
class PendingEvent:
    """即将发生的世界事件，可来自到期定时器或待匹配的世界触发器。"""

    text: str
    location_id: str
    source: Literal["timer", "trigger"]
    propagation: Propagation = "normal"


@dataclass(frozen=True, slots=True)
class IntentionBundle:
    """Phase 1 的输出结果：汇总单个场景内的全部角色意图与待发生事件。"""

    scene_id: str
    character_intents: list[CharacterIntent]
    pending_events: list[PendingEvent]


class IntentionCollector:
    """Phase 1 收集器：纯函数式汇总当前场景的角色意图与环境事件。"""

    @staticmethod
    def collect_intents(
        state: WorldState,
        scene_id: str,
        declarations: Sequence[_IntentDeclaration],
    ) -> IntentionBundle:
        """汇总角色行动打算、已到期的定时器以及待匹配的世界触发器。"""
        intents = [
            CharacterIntent(name=decl.name, intention=decl.intention, speech=decl.speech)
            for decl in declarations
        ]
        due_timers = [
            PendingEvent(
                text=timer.text,
                location_id=timer.location_id,
                source="timer",
                propagation=timer.propagation,
            )
            for timer in state.timers
            if timer.at <= state.clock
        ]
        triggers = [
            PendingEvent(
                text=trigger.text,
                location_id=trigger.location_id,
                source="trigger",
                propagation=trigger.propagation,
            )
            for trigger in state.world_triggers
        ]
        return IntentionBundle(
            scene_id=scene_id,
            character_intents=intents,
            pending_events=due_timers + triggers,
        )
