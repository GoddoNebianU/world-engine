"""统一管理提示词拼接：输入类型化的世界状态，输出对话消息列表。

# allow: SIZE_OK — 集中存放各角色的提示词组装函数，静态长文本已拆分至 corpus 包。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from world_engine.corpus import HEAD, META_BAN, render
from world_engine.dialogue import settled_text
from world_engine.events import WorldEvent, render_events
from world_engine.schemas import GOAL_STATUS_LABELS, SCENE_DESCRIPTION_ATTRIBUTE, WorldTrigger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from world_engine.events import EventLog
    from world_engine.llm import Messages
    from world_engine.schemas import GoalTree, LegislativeMandate, PendingResolution
    from world_engine.state import CharacterState, ItemState, MemoryEntry, WorldState

PENDING_REASON_LABELS: dict[str, str] = {
    "exhausted": "路径耗尽（子目标已全部结项，主线仍悬而未决）",
    "stalled": "久悬（连续多个评估周期没有新进展）",
}


def time_tail(state: WorldState) -> str:
    """生成当前时间段落，用作多处 user 消息的结尾。"""
    return f"### 当前时间\n{state.format_clock()}（第 {state.step} 回合）"


def present_text(state: WorldState, location_id: str) -> str:
    """返回指定地点的在场角色名单（以顿号分隔），无人时返回「（无人）」。"""
    return "、".join(c.name for c in state.characters_at(location_id)) or "（无人）"


def _worldview_text(state: WorldState) -> str:
    if state.worldview is None:
        return ""
    return f"### 世界设定\n{state.worldview.statement}\n{META_BAN}\n\n"


def _storyteller_text(state: WorldState) -> str:
    if state.storyteller is None:
        return ""
    teller = state.storyteller
    return (
        "### 讲述者\n"
        f"姓名：{teller.name}\n"
        f"倾向：{teller.tendency}\n"
        "角色的目标取舍与剧情推进方向必须符合该倾向。\n\n"
    )


def stable_preamble(state: WorldState) -> str:
    """组装整局通用的静态前缀：固定说明、世界观与讲述者。

    DeepSeek 的缓存按请求前缀匹配生效，因此将固定不变的设定放在最前面、动态变化的状态放在后面，
    便于多次调用之间复用缓存。
    """
    return f"{HEAD}\n\n{_worldview_text(state)}{_storyteller_text(state)}"


# 提示词中单条事件正文的截断字数；提示词内只展示简短梗概，完整正文保存在事件流中。
_EVENT_CLIP: int = 80


@dataclass(frozen=True, slots=True)
class CharacterContext:
    """单个角色的提示词上下文，包含角色自身状态及其所能感知到的事件列表。"""

    character: CharacterState
    visible_events: Sequence[WorldEvent]


@dataclass(frozen=True, slots=True)
class IntentionEntry:
    """单个行动角色在当前回合的行动打算。"""

    name: str
    intention: str
    speech: str | None = None  # 想顺口说出的一句台词，随行动打算一并传入叙事合成
    carried_for: int = 0


def perceive_context(
    events: EventLog, state: WorldState, character: CharacterState
) -> CharacterContext:
    """按角色的感知范围筛选可见事件（包括相邻地点传来的大动静），生成提示词上下文。"""
    if not character.is_present or character.location_id not in state.locations:
        return CharacterContext(character=character, visible_events=())
    return CharacterContext(
        character=character,
        visible_events=events.perceive(
            character.name,
            character.location_id,
            viewer_neighbors=frozenset(state.locations[character.location_id].neighbors),
        ),
    )


def deliberation_messages(  # noqa: PLR0913 — 各纠偏项分别对应独立场景，保持具名参数更直观
    state: WorldState,
    context: CharacterContext,
    refused: str | None = None,
    *,
    mandate_refusal: LegislativeMandate | None = None,
    director_directive: str | None = None,
    repeat_refused: str | None = None,
) -> Messages:
    """组装角色思考提示词：以第一人称生成内心想法，并提炼出下一步行动意图。

    ``mandate_refusal`` 用于补填缺失的主线或子目标，``director_directive`` 用于传达导演对偏离
    目标意图的纠偏指令，``repeat_refused`` 用于拦截与上一轮完全重复的意图。各类纠偏说明均附加在
    user 消息末尾，以保证 system 消息跨角色完全一致，从而复用前缀缓存。
    """
    character = context.character
    correction_tail = (
        """

### 纠偏
上一次输出出现了跳出角色的元评论，已被驳回。请完全站在角色的立场上，以第一人称在故事内部思考，不要评价剧本或扮演本身，也不要拒绝扮演该角色。"""
        if refused is not None
        else ""
    )
    refused_block = (
        f"\n\n### 上一次输出（出戏示例，请勿再犯）\n{refused}" if refused is not None else ""
    )
    system = render("roles/deliberation.md", preamble=stable_preamble(state))
    plan_block = ""
    if character.standing is not None:
        status = "已到期" if character.standing.expired_at(state.clock) else "存续中"
        plan_block = (
            f"\n\n### 当前打算（{status}）\n"
            f"{character.standing.text}\n（已持续 {state.clock - character.standing.born} 分钟："
            "接下来是继续推进、调整做法还是就此作罢，请根据眼下的情况决定）"
        )
    loud_from = frozenset(state.locations[character.location_id].neighbors)
    mandate_tail = (
        f"\n\n### 纠偏\n{_MANDATE_REFUSALS[mandate_refusal]}" if mandate_refusal is not None else ""
    )
    # 导演能看到全局，纠偏仅触发角色自己重想，不转述可能包含别处消息的原文。
    directive_tail = (
        """
### 纠偏（导演指令）
对照你亲历的事情重看当前目标。已经办妥的事不必再问，受阻时换个做法。"""
        if director_directive is not None
        else ""
    )
    repeat_tail = (
        f"""

### 纠偏（意图复读）
上一轮输出的意图与先前的打算一字不差，请换用具体的、能改变眼下局面的行动表述。
旧稿（请勿原样照搬）：
{repeat_refused}"""
        if repeat_refused is not None
        else ""
    )
    tails = f"{correction_tail}{mandate_tail}{directive_tail}{repeat_tail}{refused_block}"
    character_block = _character_block(character)
    user = f"""### 可感知的最近事件
{
        events_text(
            state,
            context.visible_events,
            loud_from=loud_from,
            viewer_name=character.name,
        )
    }

### 已经听到的承诺与拒绝（不要反复确认）
{settled_text(context.visible_events)}

### 角色资料
{character_block}{plan_block}{_mandate_block(character.goal_tree)}

### 剧本地点清单
{locations_text(state)}

### 所在场景
{scene_text(state, character.location_id, viewer=character.name)}

    {time_tail(state)}{tails}"""
    return [("system", system), ("user", user)]


# 当模型漏填必答的目标字段时，重试提示词中附带的补充说明。
_MANDATE_REFUSALS: dict[LegislativeMandate, str] = {
    "mainline": (
        "上一次输出漏填了 new_mainline。主线已终局，必须立下新主线："
        "请在 new_mainline 字段中用一句话写明他接下来要转向的新主线。"
    ),
    "subgoals": (
        "上一次输出漏填了 new_subgoals。当前主线还没有具体的推进步骤，必须拆解子目标："
        "请在 new_subgoals 字段中写出 2-4 条由浅入深、可检验的具体步骤。"
    ),
}


def _mandate_block(tree: GoalTree) -> str:
    """根据角色目标树的状态，提示模型补齐新主线或拆解子目标。"""
    if tree.main.status != "active":
        return (
            "\n\n### 必答：立新主线\n他的主线已终局。本次输出必须填写 new_mainline："
            "请结合眼下的处境为他确立一条新主线，用一句话写成可检验的目标。"
        )
    if not tree.subs:
        return (
            "\n\n### 必答：拆解台阶\n他的主线还没有拆分子目标。本次输出必须填写 new_subgoals："
            "请列出 2-4 条由浅入深、可检验的具体步骤，一步步通往主线目标。"
        )
    return ""


def _recent_events_block(state: WorldState, events: Sequence[WorldEvent]) -> str:
    """生成导演提示词开头的最近事件段落。"""
    return f"### 最近事件\n{events_text(state, events)}\n\n"


def _intent_alignment_text(state: WorldState) -> str:
    """列出各角色当前的行动打算，供导演核对是否偏离目标；玩家注入的意图会专门注明无需评判。"""
    lines: list[str] = []
    for character in state.characters.values():
        if not character.is_present:
            continue
        standing = character.standing
        if standing is None:
            continue
        if standing.from_player:
            lines.append(f"- {character.name}：（玩家注入的意图，不判对齐）")
        else:
            lines.append(f"- {character.name}：{standing.text}")
    return "\n".join(lines) or "（无）"


def director_messages(
    state: WorldState,
    recent_events: Sequence[WorldEvent],
    act_above: int,
    pending: Sequence[PendingResolution] = (),
) -> Messages:
    """组装导演评估提示词：包含目标节点判定、待收口清单、张力评分与意图纠偏。

    剧情简报（故事主轴、人物走向及待触发事件）仅注入导演提示词，供其把握整体节奏，不向角色暴露。
    """
    system = render("roles/director.md", preamble=stable_preamble(state), act_above=str(act_above))
    baseline = (
        f"{state.last_tension}（对比本次，给出趋势判断）"
        if state.last_tension is not None
        else "本次为首次评估，无基线"
    )
    user = f"""{_recent_events_block(state, recent_events)}### 各角色状态
{public_characters_text(state, with_progress=True)}

### 各角色目标树（progress 的 node 逐字取自其中的 main 或子目标 id）
{_goal_trees_text(state, [c.name for c in state.characters.values() if c.is_present])}

### 当前意图（对照目标树判断是否朝目标推进）
{_intent_alignment_text(state)}

### 待收口（本轮必答）
{_pending_text(pending)}

### 张力基线
上次评估张力 {baseline}
{_story_brief(state)}
{time_tail(state)}"""
    return [("system", system), ("user", user)]


def condense_messages(entries: Sequence[MemoryEntry]) -> Messages:
    """组装早期记忆压缩提示词：将多条旧记忆浓缩为一段简明摘要。"""
    system = f"""{HEAD}

## 任务
请将角色的这一段早期记忆浓缩成一段摘要，保留对后续行动影响最大的关键事实（如关系变化、恩怨、承诺、计划与秘密），切勿改动人名。

## 输出
{{"summary": "……"}}"""
    user = "\n".join(f"- [{entry.t}] {entry.text}" for entry in entries)
    return [("system", system), ("user", user)]


def changes_menu(state: WorldState) -> str:
    """根据当前世界策略，列出状态裁决者可提交的变更类型清单。"""
    lines = [
        (
            '- {"kind": "set_attribute", "actor": "执行人", '
            '"subject": "角色名、物品名或地点(id或名)", '
            '"attribute": "属性名", "value": "新值"}'
        ),
        (
            f'- {{"kind": "set_attribute", "actor": "执行人", '
            '"subject": "本场景地点id", '
            f'"attribute": "{SCENE_DESCRIPTION_ATTRIBUTE}", "value": "改写后的场景描述"}}'
            "（仅当本轮叙事实质改变了该地点的陈设或环境时使用，80-200 字，"
            "只描写该地点边界内的静态环境；若无实质改变请勿提交）"
        ),
        (
            '- {"kind": "move", "actor": "执行人", '
            '"subject": "角色名或物品名", "to_location": "地点id", '
            '"holder": "新持有者角色名或 null"}'
        ),
        (
            '- {"kind": "depart", "actor": "执行人", '
            '"subject": "角色名", "destination_note": "一句去向说明或 null"}'
            "（仅当本场角色已明确越过可模拟边界、离开当前场景时使用；"
            "只是说要走、走到门边、上车或发动车辆时不要提交）"
        ),
    ]
    if state.policies.item_lifecycle:
        lines += [
            (
                '- {"kind": "spawn_item", "actor": "执行人", '
                '"name": "新物品名", "location_id": "本场景地点id", '
                '"holder": "角色名或 null", "attributes": {}}'
            ),
            (
                '- {"kind": "remove_item", "actor": "执行人", '
                '"subject": "物品名"}（消耗、损毁或丢弃物品时使用）'
            ),
        ]
    return "\n".join(lines)


def _clock_text(state: WorldState, at: int) -> str:
    total = state.day_start_minutes + at
    return f"{total // 60 % 24:02d}:{total % 60:02d}"


def _trigger_axes(trigger: WorldTrigger) -> str:
    axes = [f"kind={trigger.kind}"]
    if trigger.location:
        axes.append(f"location={trigger.location}")
    if trigger.subject:
        axes.append(f"subject={trigger.subject}")
    return " ".join(axes)


def _story_brief(state: WorldState) -> str:
    """渲染仅供导演参考的剧情简报，包括主线脉络、人物走向和待触发的世界事件。"""
    brief = state.story

    def place(location_id: str) -> str:
        loc = state.locations.get(location_id)
        return loc.name if loc is not None else location_id

    pending_timers = [
        f"- [时钟锚 @ {_clock_text(state, t.at)}｜{place(t.location_id)}] {t.text}"
        for t in state.timers
    ]
    pending_triggers = [
        f"- [事件锚 {_trigger_axes(t)}｜{place(t.location_id)}] {t.text}"
        for t in state.world_triggers
    ]
    casting_notes: dict[str, str] = dict(brief.casting) if brief is not None else {}
    casting = [f"- {name}：{note}" for name, note in casting_notes.items()]
    sections: list[str] = []
    if brief is not None and brief.arc:
        sections.append(f"### 脊柱（走向与节奏）\n{brief.arc}")
    if casting:
        sections.append("### 人物走向\n" + "\n".join(casting))
    if pending_timers or pending_triggers:
        beats = "\n".join(pending_timers + pending_triggers)
        sections.append(f"### 待触发节拍（即将发生的世界事件）\n{beats}")
    if not sections:
        return ""
    body = "\n\n".join(sections)
    return f"""

### 剧情简报（仅供判定与张力参考：其中的编剧设定不得复述进 progress 的 note）
{body}"""


def render_goal_tree(character: CharacterState, *, include_notes: bool = True) -> str:
    """将单个角色的目标树渲染为紧凑的提示词文本。"""
    tree = character.goal_tree
    head = f"主线「{tree.main.text}」（{GOAL_STATUS_LABELS[tree.main.status]}）"
    lines = [head + _note_suffix(tree.main.note) if include_notes else head]
    ready_ids = {sub.id for sub in tree.ready()}
    for sub in tree.subs:
        if sub.id in ready_ids:
            note = _note_suffix(sub.note) if include_notes else ""
            lines.append(f"├▶ {sub.id}：{sub.text}（可推进）{note}")
        elif sub.status == "active":
            waiting = "、".join(sub.requires)
            lines.append(f"├⋯ {sub.id}：{sub.text}（待「{waiting}」）")
        else:
            lines.append(f"├✦ {sub.id}：{sub.text}（{GOAL_STATUS_LABELS[sub.status]}）")
        if sub.check and sub.status == "active":
            lines.append(f"  完成条件：{sub.check.model_dump_json(exclude_none=True)}")
    return "\n".join(lines)


def _note_suffix(note: str) -> str:
    return f"——{note}" if note else ""


def _goal_trees_text(state: WorldState, names: Sequence[str]) -> str:
    """渲染指定角色列表的目标树，供目标判定时按节点名称引用。"""
    if not names:
        return "（无）"
    blocks: list[str] = []
    for name in names:
        character = state.characters.get(name)
        if character is None:
            continue
        indented = "\n".join(f"  {line}" for line in render_goal_tree(character).splitlines())
        guard = "  - 目标受保护：不可失败/搁置\n" if character.goal_invincible else ""
        blocks.append(f"- {name}\n{guard}{indented}")
    return "\n".join(blocks)


def _pending_text(pending: Sequence[PendingResolution]) -> str:
    if not pending:
        return "（无）"
    return "\n".join(
        f"- {item.name}｜{item.node}｜{PENDING_REASON_LABELS[item.reason]}" for item in pending
    )


def scene_text(state: WorldState, location_id: str, viewer: str | None = None) -> str:
    """渲染场景信息；指定 ``viewer`` 时，仅本人持有的物品展示私密属性，他人物品只展示公开属性。"""
    location = state.locations[location_id]
    present = present_text(state, location_id)
    items_text = _items_text(state.items_at(location_id), viewer)
    return (
        f"{location.name}（地点id: {location.id}）\n{location.description}\n"
        f"在场角色：{present}\n在场物品：{items_text}"
    )


def _items_text(items: Sequence[ItemState], viewer: str | None) -> str:
    """仅持有人本人可读物品私密属性。"""
    if not items:
        return "（无）"
    lines: list[str] = []
    for item in items:
        holder = f"（{item.holder} 手中）" if item.holder else ""
        if item.container:
            holder = f"（在{item.container}内）"
        attrs = "，".join(
            f"{k}={v}"
            for k, v in item.attributes.items()
            if not k.startswith("私密/") or (viewer is not None and viewer == item.holder)
        )
        line = f"- 「{item.name}」{holder}"
        if attrs:
            line += f"：{attrs}"
        lines.append(line)
    return "\n".join(lines)


def _character_block(character: CharacterState, memory_limit: int = 12) -> str:
    background = list(character.card.memories)
    recent = character.memories[-memory_limit:]
    earlier = [
        m.text for m in character.memories[:-memory_limit] if m.text.startswith("[早期记忆摘要]")
    ]
    entries = dict.fromkeys([*background, *earlier, *(m.text for m in recent)])
    memories = "\n".join(f"- {text}" for text in entries) or "（无）"
    attributes = "，".join(f"{k}={v}" for k, v in character.attributes.items()) or "（无）"
    speech = f"\n口吻：{character.card.speech_style}" if character.card.speech_style else ""
    traits = (
        f"\n特质：{'，'.join(f'{k}={v}' for k, v in character.card.traits.items())}"
        if character.card.traits
        else ""
    )
    history = ""
    if character.goal_history:
        last_main = character.goal_history[-1].main.text
        history = f"\n既往主线 {len(character.goal_history)} 段，最近一段「{last_main}」"
    attrs_block = f"\n当前属性：{attributes}"
    memories_block = f"\n近期记忆：\n{memories}"
    goal_guard = "\n目标特性：不可失败或搁置，只能推进或达成。" if character.goal_invincible else ""
    return (
        f"姓名：{character.name}\n人设：{character.card.persona}{speech}{traits}"
        f"{attrs_block}{memories_block}"
        f"\n目标：\n{render_goal_tree(character, include_notes=False)}{history}{goal_guard}"
    )


def public_characters_text(
    state: WorldState,
    characters: Sequence[CharacterState] | None = None,
    *,
    with_progress: bool = False,
    with_persona: bool = True,
    with_attributes: bool = True,
) -> str:
    """渲染角色的公开资料（人设、口吻与当前属性，不包含内心秘密）。"""
    if characters is None:
        characters = [c for c in state.characters.values() if c.is_present]
    if not characters:
        return "（本场景无其他角色）"
    lines: list[str] = []
    for character in characters:
        line = f"- {character.name}"
        if with_persona:
            line += f"：{character.card.persona}"
            if character.card.speech_style:
                line += f"（口吻：{character.card.speech_style}）"
            if with_attributes and character.attributes:
                attrs = "，".join(
                    f"{k}={v}" for k, v in character.attributes.items() if not k.startswith("私密/")
                )
                if attrs:
                    line += f"（属性：{attrs}）"
        if with_progress:
            note = character.goal_tree.main.note
            if note:
                line += f"｜近况：{note}"
        lines.append(line)
    return "\n".join(lines)


def events_text(
    state: WorldState,
    events: Sequence[WorldEvent],
    *,
    loud_from: frozenset[str] = frozenset(),
    viewer_name: str | None = None,
) -> str:
    """将事件列表格式化为提示词文本；``loud_from`` 为当前地点可听见的相邻地点集合。"""
    if not events:
        return "（无）"
    names = {loc_id: loc.name for loc_id, loc in state.locations.items()}
    names.update({loc_id: loc.name for loc_id, loc in state.retired_locations.items()})
    return render_events(
        events,
        names,
        clip=_EVENT_CLIP,
        full_step=state.step,
        loud_from=loud_from,
        viewer_name=viewer_name,
    )


def locations_text(state: WorldState) -> str:
    """列出剧本中的所有合法地点（ID 与名称）以及可直达出口。"""
    lines = [
        (
            f"- {loc.id}：{loc.name}（可直接前往：{'、'.join(loc.exits)}）"
            if loc.exits
            else f"- {loc.id}：{loc.name}"
        )
        for loc in state.locations.values()
    ]
    exits = [loc.id for loc in state.locations.values() if loc.attributes.get("出口") == "是"]
    if exits:
        lines.append(f"只有在{'、'.join(exits)}才能用 depart 离开模拟区域。")
        lines.append(
            "区域内取物、挪车用 move 或 set_attribute；角色移动只能前往当前地点的直达出口。"
        )
    return "\n".join(lines)
