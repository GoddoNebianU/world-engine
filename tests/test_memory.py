"""角色记忆追加与早期记忆摘要压缩的单元测试。"""

from __future__ import annotations

from world_engine.memory import append_notes, condense, needs_condense
from world_engine.schemas import CharacterCard, GoalTree, MainGoal
from world_engine.state import CharacterState, MemoryEntry, Minutes


def _char() -> CharacterState:
    return CharacterState(
        card=CharacterCard(name="甲", persona="卡。"),
        goal_tree=GoalTree(main=MainGoal(text="目标。")),
        goal_history=[],
        location_id="room",
        next_free=Minutes(0),
        attributes={},
        memories=[],
        standing=None,
        waiting=None,
        directive=None,
        retirable=True,
        goal_invincible=False,
        presence="present",
        departed_at=None,
        last_location_id=None,
        depart_note=None,
    )


def test_append_notes_skips_blank_and_returns_count() -> None:
    character = _char()
    added = append_notes(character, ["记了一笔。", "   ", "", "又记一笔。"], t=Minutes(10))
    assert added == 2
    assert [m.text for m in character.memories] == ["记了一笔。", "又记一笔。"]
    assert all(m.t == 10 for m in character.memories)


def test_needs_condense_boundary() -> None:
    character = _char()
    assert not needs_condense(character, cap=2)
    _ = append_notes(character, ["一", "二"], t=Minutes(0))
    assert not needs_condense(character, cap=2)
    _ = append_notes(character, ["三"], t=Minutes(1))
    assert needs_condense(character, cap=2)


def test_condense_keeps_tail_and_anchors_summary_at_oldest_time() -> None:
    character = _char()
    for i in range(5):
        _ = append_notes(character, [f"记忆{i}"], t=Minutes(i))
    condense(character, keep_last=2, summary="早期的事。")
    assert [m.text for m in character.memories] == ["[早期记忆摘要] 早期的事。", "记忆3", "记忆4"]
    assert character.memories[0].t == 0


def test_repeated_compression_keeps_source_order() -> None:
    character = _char()
    character.memories = [
        MemoryEntry(t=Minutes(i), text="原话。", source_ids=(i,)) for i in range(1, 6)
    ]
    condense(character, keep_last=2, summary="第一次。")
    condense(character, keep_last=1, summary="第二次。")
    assert [m.source_ids for m in character.memories] == [(1, 2, 3, 4), (5,)]
