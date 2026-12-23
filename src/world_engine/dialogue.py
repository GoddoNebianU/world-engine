"""按当时听众跟踪承诺、拒绝和重复发言。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from world_engine.events import EventLog, WorldEvent
    from world_engine.schemas import Speech


def settled_text(events: Sequence[WorldEvent]) -> str:
    """只从角色已经感知的事件中按议题取其最新表态。"""
    latest = {
        (line.speaker, line.topic): line.text
        for event in events
        for line in event.lines
        if line.topic and line.act in {"commit", "refuse"}
    }
    return (
        "\n".join(f"- {who}（{topic}）「{text}」" for (who, topic), text in latest.items())
        or "（无）"
    )


def _key(line: Speech) -> tuple[str, str, str | None, str]:
    return (
        line.speaker,
        line.visibility,
        line.addressee,
        re.sub(r"[\W_]+", "", line.text),
    )


def fresh_lines(log: EventLog, present: Sequence[str], lines: Sequence[Speech]) -> list[Speech]:
    """相同听众不重复听同一句话。新听众、不同私语对象或改变决定时保留。"""
    heard: dict[tuple[str, str, str | None, str], set[str]] = {}
    decisions: dict[tuple[str, str], dict[str, str]] = {}
    for event in log.recent(60):
        for prior in event.lines:
            audience = event.present_names or []
            heard.setdefault(_key(prior), set()).update(audience)
            if prior.topic and prior.act in {"commit", "refuse"}:
                decisions.setdefault((prior.speaker, prior.topic), {}).update(
                    dict.fromkeys(audience, prior.act)
                )
    kept: list[Speech] = []
    for line in lines:
        viewers = (
            {line.speaker, line.addressee}
            if line.visibility == "private" and line.addressee is not None
            else set(present)
        )
        known = heard.setdefault(_key(line), set())
        if (
            line.topic
            and line.act == "ask"
            and any(
                topic == line.topic and viewers <= votes.keys()
                for (_, topic), votes in decisions.items()
            )
        ):
            continue
        if line.topic and line.act in {"commit", "refuse"}:
            votes = decisions.setdefault((line.speaker, line.topic), {})
            if all(votes.get(name) == line.act for name in viewers):
                continue
            votes.update(dict.fromkeys(viewers, line.act))
        elif viewers <= known:
            continue
        kept.append(line)
        known.update(viewers)
    return kept
