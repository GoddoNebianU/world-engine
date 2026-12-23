"""角色的只追加记忆列表与超限压缩。

角色的记忆条目平时只做追加；当条目数超过配置上限时，会将较早的记忆调用模型压缩为一条摘要。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from world_engine.events import event_visible_to
from world_engine.state import CharacterState, MemoryEntry, Minutes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from world_engine.events import WorldEvent
    from world_engine.state import WorldState


def remember(state: WorldState, event: WorldEvent, number: int) -> None:
    """逐人投影已提交事件，来源是当前存档中从一开始的事件行号。"""
    for character in state.characters.values():
        if not event_visible_to(
            event,
            character.name,
            character.location_id,
            viewer_neighbors=frozenset(state.locations[character.location_id].neighbors),
        ):
            continue
        if character.name in (event.nearby_names or []):
            text = "（隔处传来）" + event.result[:80]
        elif event.kind == "speech" and event.visibility == "private":
            text = (
                f"{event.owner_name}对{'、'.join(event.influenced_names)}私下说：「{event.result}」"
            )
        else:
            text = event.result
        if text.strip():
            character.memories.append(MemoryEntry(t=event.start, text=text, source_ids=(number,)))


def append_notes(character: CharacterState, notes: Sequence[str], t: Minutes) -> int:
    """向角色记忆中追加非空条目，返回实际新增的条数。"""
    added = 0
    for note in notes:
        stripped = note.strip()
        if not stripped:
            continue
        character.memories.append(MemoryEntry(t=t, text=stripped))
        added += 1
    return added


def needs_condense(character: CharacterState, cap: int) -> bool:
    """判断角色的记忆条数是否已超过配置上限。"""
    return len(character.memories) > cap


def condense(character: CharacterState, keep_last: int, summary: str) -> None:
    """保留最近 ``keep_last`` 条记忆，将其余早期记忆替换为一条汇总摘要。"""
    if not character.memories:
        return
    oldest_t = character.memories[0].t
    kept = character.memories[-keep_last:] if keep_last > 0 else []
    older = character.memories[: len(character.memories) - len(kept)]
    sources = tuple(dict.fromkeys(i for entry in older for i in entry.source_ids))
    character.memories = [
        MemoryEntry(t=oldest_t, text=f"[早期记忆摘要] {summary}", source_ids=sources),
        *kept,
    ]
