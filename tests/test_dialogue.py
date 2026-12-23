"""发言约束、当时听众与议题去重。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from world_engine.dialogue import fresh_lines, settled_text
from world_engine.director import observed_completions
from world_engine.events import EventLog, WorldEvent
from world_engine.schemas import (
    GoalCheck,
    GoalTree,
    MainGoal,
    MoveSubject,
    Speech,
    SpeechCheck,
    SubGoal,
)
from world_engine.state import Applied, Minutes, WorldState, initial_state

if TYPE_CHECKING:
    from world_engine.config import WorldConfig

_PROMISE = Speech(speaker="甲", text="我同意。", act="commit", topic="接人")
_REPLY = Speech(speaker="甲", text="行，我去接。", act="commit", topic="接人")


def _event(line: Speech, people: tuple[str, ...] = ("甲", "乙")) -> WorldEvent:
    """构造发言时的听众快照。"""
    private = line.visibility == "private"
    return WorldEvent(
        start=Minutes(0),
        end=None,
        step=1,
        kind="speech" if private else "narrative",
        owner_name=line.speaker if private else None,
        intention="",
        result=line.text,
        prose=None,
        effects=[],
        lines=[line],
        speakers=[],
        location_id="room",
        influenced_names=[line.addressee] if private and line.addressee else list(people),
        visibility="private" if private else "public",
        propagation="normal",
        goal_node=None,
        present_names=list(people),
        nearby_names=[],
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
    private = _PROMISE.model_copy(update={"addressee": "乙", "visibility": "private"})
    log = EventLog([_event(private)])
    assert not settled_text(log.perceive("丙")).startswith("-")
    assert fresh_lines(log, ["甲", "丙"], [_REPLY]) == [_REPLY]


def test_plain_dialogue_ignores_punctuation_but_not_addressee() -> None:
    first = Speech(speaker="甲", text="等等！")
    again = Speech(speaker="甲", text="等等。")
    private = again.model_copy(update={"addressee": "乙", "visibility": "private"})
    assert fresh_lines(EventLog(), ["甲", "乙"], [first, again, private]) == [first, private]


@pytest.mark.parametrize(
    ("line", "audience", "expected"),
    [
        (_PROMISE, ("甲", "乙"), 1),
        (
            _PROMISE.model_copy(update={"addressee": "乙", "visibility": "private"}),
            ("甲", "乙"),
            1,
        ),
        (
            _PROMISE.model_copy(update={"addressee": "丙", "visibility": "private"}),
            ("甲", "丙"),
            0,
        ),
        (_PROMISE.model_copy(update={"speaker": "乙"}), ("甲", "乙"), 0),
        (_PROMISE.model_copy(update={"act": "ask"}), ("甲", "乙"), 0),
        (_REPLY, ("甲", "乙"), 0),
    ],
)
def test_speech_check_requires_exact_participants_act_and_terms(
    world_config: WorldConfig, line: Speech, audience: tuple[str, ...], expected: int
) -> None:
    state = initial_state(world_config)
    tree = state.characters["甲"].goal_tree
    check = tree.subs[0].check
    assert isinstance(check, SpeechCheck)
    sub = tree.subs[0].model_copy(update={"check": check.model_copy(update={"topic": "接人"})})
    state.characters["甲"].goal_tree = tree.model_copy(update={"subs": [sub]})
    event = _event(line, audience)
    if "丙" in audience:
        state.characters["丙"] = state.characters["乙"].model_copy(deep=True)
    updates = observed_completions(state, event)
    assert len(updates) == expected
    assert all(u.subject == "甲" and u.node == "子甲" for u in updates)


def _goal_state(world_config: WorldConfig, check: GoalCheck) -> WorldState:
    """构造带单个验收步骤的甲，用于纯逻辑核对目标结算。"""
    state = initial_state(world_config)
    state.characters["甲"].goal_tree = GoalTree(
        main=MainGoal(text="测试主线。", close_on_subgoals=True),
        subs=[SubGoal(id="步骤", text="完成步骤。", check=check)],
    )
    return state


def test_ask_does_not_complete_goal_until_answer_on_topic(
    world_config: WorldConfig,
) -> None:
    check = SpeechCheck(speaker="乙", audience="甲", act="state", topic="床板处理", terms=[])
    state = _goal_state(world_config, check)
    ask = Speech(
        speaker="甲",
        addressee="乙",
        act="ask",
        topic="床板处理",
        text="床板怎么处理？",
    )
    assert observed_completions(state, _event(ask, ("甲", "乙"))) == []
    wrong = Speech(
        speaker="乙",
        addressee="甲",
        act="state",
        topic="今晚七点接孩子",
        text="七点还得去接霍莉。",
    )
    assert observed_completions(state, _event(wrong, ("甲", "乙"))) == []
    answer = Speech(
        speaker="乙",
        addressee="甲",
        act="state",
        topic="床板处理",
        text="床板先放到门廊。",
    )
    updates = observed_completions(state, _event(answer, ("甲", "乙")))
    assert [update.subject for update in updates] == ["甲"]
    assert state.characters["甲"].goal_tree.main.status == "active"
    assert isinstance(state.apply_change(updates[0]), Applied)
    tree = state.characters["甲"].goal_tree
    assert tree.subs[0].status == "completed"
    assert tree.main.status == "completed"


def test_same_keyword_without_topic_match_cannot_complete_goal(
    world_config: WorldConfig,
) -> None:
    check = SpeechCheck(
        speaker="乙",
        audience="甲",
        act="state",
        topic="霍莉今晚住处",
        terms=["霍莉"],
    )
    state = _goal_state(world_config, check)
    same_word = Speech(
        speaker="乙",
        addressee="甲",
        act="state",
        topic="今晚七点接孩子",
        text="七点还得去接小沃尔特和霍莉。",
    )
    assert observed_completions(state, _event(same_word, ("甲", "乙"))) == []
    match = Speech(
        speaker="乙",
        addressee="甲",
        act="state",
        topic="霍莉今晚住处",
        text="霍莉今晚睡在玛丽家。",
    )
    assert len(observed_completions(state, _event(match, ("甲", "乙")))) == 1


def test_request_cannot_complete_physical_move_goal(world_config: WorldConfig) -> None:
    check = MoveSubject(subject="茶杯", to_location="room", holder="乙")
    state = _goal_state(world_config, check)
    request = Speech(
        speaker="甲",
        addressee="乙",
        act="request",
        topic="交接茶杯",
        text="把茶杯交给乙。",
    )
    assert observed_completions(state, _event(request, ("甲", "乙"))) == []
    change = MoveSubject(actor="乙", subject="茶杯", to_location="room", holder="乙")
    assert isinstance(state.apply_change(change), Applied)
    physical = WorldEvent(
        start=Minutes(0),
        end=None,
        step=1,
        kind="narrative",
        owner_name=None,
        intention="乙接过茶杯。",
        result="茶杯交由乙持有。",
        prose=None,
        effects=[change],
        lines=[],
        speakers=[],
        location_id="room",
        influenced_names=[],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=["甲", "乙"],
        nearby_names=[],
    )
    updates = observed_completions(state, physical)
    assert [update.subject for update in updates] == ["甲"]
    assert isinstance(state.apply_change(updates[0]), Applied)
    assert state.characters["甲"].goal_tree.subs[0].status == "completed"


def test_private_speech_check_only_notifies_participants(world_config: WorldConfig) -> None:
    check = SpeechCheck(speaker="乙", audience="甲", act="commit", topic="秘密约定", terms=[])
    state = _goal_state(world_config, check)
    state.characters["丙"] = state.characters["甲"].model_copy(deep=True)
    line = Speech(
        speaker="乙",
        addressee="甲",
        visibility="private",
        act="commit",
        topic="秘密约定",
        text="我答应你。",
    )
    private = WorldEvent(
        start=Minutes(0),
        end=None,
        step=1,
        kind="speech",
        owner_name="乙",
        intention="",
        result=line.text,
        prose=None,
        effects=[],
        lines=[line],
        speakers=[],
        location_id="room",
        influenced_names=["甲"],
        visibility="private",
        propagation="normal",
        goal_node=None,
        present_names=["乙", "甲"],
        nearby_names=[],
    )
    assert [update.subject for update in observed_completions(state, private)] == ["甲"]
