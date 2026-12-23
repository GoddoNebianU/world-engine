"""场景叙事所需的宣言和公开事件。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from world_engine.events import WorldEvent
    from world_engine.prompts import IntentionEntry


@dataclass(frozen=True, slots=True)
class IntentionBundle:
    """同一场景的初稿和重写共用这份上下文。"""

    scene_id: str
    character_intents: Sequence[IntentionEntry]
    recent_events: Sequence[WorldEvent] = ()
