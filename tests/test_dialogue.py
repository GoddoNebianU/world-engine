"""发言约束、当时听众与议题去重。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from world_engine.dialogue import fresh_lines, settled_text
from world_engine.director import observed_completions
from world_engine.events import EventLog, WorldEvent
from world_engine.schemas import Speech
from world_engine.state import Minutes, initial_state

if TYPE_CHECKING:
    from world_engine.config import WorldConfig

_PROMISE = Speech(speaker="甲", text="我同意。", act="commit", topic="接人")
_REPLY = Speech(speaker="甲", text="行，我去接。", act="commit", topic="接人")


def _event(line: Speech, people: tuple[str, ...] = ("甲", "乙")) -> WorldEvent:
    """构造发言时的听众快照。"""
    return WorldEvent(
        step=1,
        start=Minutes(0),
        kind="speech" if line.listener else "narrative",
        owner_name=line.speaker if line.listener else None,
        intention="",
        result=line.text,
        location_id="room",
        lines=[line],
        influenced_names=[line.listener] if line.listener else list(people),
        visibility="private" if line.listener else "public",
        present_names=list(people),
    )


def test_settled_topic_skips_rephrasing_and_repeat_questions() -> None:
    log = EventLog([_event(_PROMISE)])
    question = Speech(speaker="乙", act="ask", topic="接人", text="你还去接吗？")
    assert not fresh_lines(log, ["甲", "乙"], [_REPLY, question])
    assert fresh_lines(log, ["甲", "乙", "丙"], [_REPLY, question]) == [_REPLY]
    other = _REPLY.model_copy(update={"topic": "改到八点接人"})
    assert fresh_lines(log, ["甲", "乙"], [other]) == [other]


def test_reversal_reopens_choice_and_replaces_summary() -> None:
    log = EventLog([_event(_PROMISE)])
    refusal = Speech(speaker="甲", act="refuse", topic="接人", text="我去不了。")
    assert fresh_lines(log, ["甲", "乙"], [refusal, _REPLY]) == [refusal, _REPLY]
    log.append(_event(refusal))
    memory = settled_text(log.recent())
    assert refusal.text in memory
    assert _PROMISE.text not in memory


def test_private_agreement_does_not_silence_new_witness() -> None:
    log = EventLog([_event(_PROMISE.model_copy(update={"listener": "乙"}))])
    assert not settled_text(log.perceive("丙", "room")).startswith("-")
    assert fresh_lines(log, ["甲", "丙"], [_REPLY]) == [_REPLY]


def test_plain_dialogue_ignores_punctuation_but_not_addressee() -> None:
    first = Speech(speaker="甲", text="等等！")
    again = Speech(speaker="甲", text="等等。")
    private = again.model_copy(update={"listener": "乙"})
    assert fresh_lines(EventLog(), ["甲", "乙"], [first, again, private]) == [first, private]


@pytest.mark.parametrize(
    ("line", "audience", "expected"),
    [
        (_PROMISE, ("甲", "乙"), 1),
        (_PROMISE.model_copy(update={"listener": "乙"}), ("甲", "乙"), 1),
        (_PROMISE.model_copy(update={"listener": "丙"}), ("甲", "丙"), 0),
        (_PROMISE.model_copy(update={"speaker": "乙"}), ("甲", "乙"), 0),
        (_PROMISE.model_copy(update={"act": "ask"}), ("甲", "乙"), 0),
        (_REPLY, ("甲", "乙"), 0),
    ],
)
def test_speech_check_requires_exact_participants_act_and_terms(
    world_config: WorldConfig, line: Speech, audience: tuple[str, ...], expected: int
) -> None:
    state = initial_state(world_config)
    event = _event(line, audience)
    if "丙" in audience:
        state.characters["丙"] = state.characters["乙"].model_copy(deep=True)
    updates = observed_completions(state, event)
    assert len(updates) == expected
    assert all(u.subject == "甲" and u.node == "子甲" for u in updates)
