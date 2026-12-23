"""提示词组装测试：目标树渲染、场景视野隔离、导演名册与静态前缀缓存。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from world_engine import corpus
from world_engine.config import DynamicsSettings
from world_engine.events import WorldEvent
from world_engine.prompts import (
    CharacterContext,
    changes_menu,
    condense_messages,
    deliberation_messages,
    director_messages,
    render_goal_tree,
)
from world_engine.schemas import (
    DepartSubject,
    GoalTree,
    MainGoal,
    PendingResolution,
    StoryBrief,
    StorytellerCard,
    SubGoal,
    Worldview,
)
from world_engine.state import MemoryEntry, Minutes, StandingIntention, initial_state

_CHECK = DepartSubject(subject="甲")

if TYPE_CHECKING:
    from world_engine.config import WorldConfig
    from world_engine.llm import Messages


def _text(messages: Messages) -> str:
    return "\n".join(text for _role, text in messages)


def test_deliberation_shows_standing_plan(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    character = state.characters["甲"]
    context = CharacterContext(character=character, visible_events=[])
    plain = _text(deliberation_messages(state, context))
    assert "### 当前打算" not in plain  # 无存续打算不渲染该块
    character.standing = StandingIntention(
        text="穿过大厅上楼。",
        targets=["乙"],
        born=Minutes(0),
        horizon=Minutes(20),
        from_player=False,
    )
    planned = _text(deliberation_messages(state, context))
    assert "### 当前打算（存续中）" in planned
    assert "穿过大厅上楼。" in planned
    assert '"horizon_minutes"' in planned  # 输出结构含打算时长
    state.clock = Minutes(25)
    assert "### 当前打算（已到期）" in _text(deliberation_messages(state, context))


def test_deliberation_prompt_documents_wait_channel(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    text = _text(deliberation_messages(state, context))
    output_block = text.split("## 输出", 1)[1]
    assert '"wait"' in output_block  # 输出结构区含 wait 字段
    assert "等待" in text  # 规则行说明等待通道
    assert "until_offset" in text
    assert "只有自己能感知的事件才算等到" in text  # location 只认当前地点或留空


def test_deliberation_prompt_documents_speech_channel(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    text = _text(deliberation_messages(state, context))
    output_block = text.split("## 输出", 1)[1]
    assert '"speech"' in output_block  # 输出结构区含台词字段
    assert "顺口说" in text  # 规则行说明台词通道


def test_shared_prompt_limits_character_knowledge(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    thought = deliberation_messages(state, context)[0][1]
    director_sys = director_messages(state, [], act_above=70)[0][1]
    for text in (thought, director_sys):
        assert "角色只根据自己感知的事实行动" in text  # 全局写作纪律进所有叙事类提示词
        assert "不要替玩家揣测内心" in text
    assert "不要替玩家揣测内心" not in condense_messages([])[0][1]  # 机械压缩保持精简


def test_goal_tree_rendering_marks_ready_and_blocked(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    character = state.characters["甲"]
    character.goal_tree = GoalTree(
        main=MainGoal(text="目标甲"),
        subs=[
            SubGoal(id="子甲", text="甲的子目标。", check=_CHECK, note="进行中"),
            SubGoal(id="后手", text="后续步骤。", check=_CHECK, requires=["子甲"]),
        ],
    )
    rendered = render_goal_tree(character)
    assert "主线「目标甲」" in rendered
    assert "├▶ 子甲：甲的子目标。（可推进）——进行中" in rendered
    assert "├⋯ 后手：后续步骤。（待「子甲」）" in rendered


def test_goal_tree_and_history_reach_character_block(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    text = _text(deliberation_messages(state, context))
    assert "目标甲" in text
    assert "子甲" in text  # 子目标进入想法提示词
    assert "可推进" in text
    assert "既往主线" not in text  # 没有历史时不渲染
    state.characters["甲"].goal_history = [GoalTree(main=MainGoal(text="旧主线"))]
    text_with_history = _text(deliberation_messages(state, context))
    assert "既往主线 1 段" in text_with_history
    assert "旧主线" in text_with_history


def test_deliberation_prompt_bans_meta_commentary(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    text = _text(deliberation_messages(state, context))
    assert "出戏禁令" in text
    assert '"thoughts"' in text  # 一次调用同时产出想法与意图
    assert '"intention"' in text
    assert "80 字以内" in text  # 想法是纯思维链：长度受限，产出成本压住


def test_prompt_systems_stay_byte_identical_across_characters_and_scenes(
    world_config: WorldConfig,
) -> None:
    state = initial_state(world_config)
    sys_a = deliberation_messages(
        state, CharacterContext(character=state.characters["甲"], visible_events=[])
    )[0][1]
    sys_b = deliberation_messages(
        state, CharacterContext(character=state.characters["乙"], visible_events=[])
    )[0][1]
    assert sys_a == sys_b  # system 与角色无关 → 同类调用前缀缓存可命中


def test_static_context_lives_in_system_and_volatile_parts_tail_the_user(
    world_config: WorldConfig,
) -> None:
    viewed = world_config.model_copy(update={"worldview": Worldview(statement="武侠夜话。")})
    state = initial_state(viewed)
    thought = deliberation_messages(
        state, CharacterContext(character=state.characters["甲"], visible_events=[])
    )
    system, user = thought[0][1], thought[1][1]
    assert "### 世界设定" in system  # 每局静态内容前置进 system
    assert "武侠夜话。" in system
    assert "### 世界设定" not in user
    sections = ["### 可感知的最近事件", "### 角色资料", "### 所在场景", "### 当前时间"]
    positions = [user.index(section) for section in sections]
    assert positions == sorted(positions)  # user 由稳定到易变：追加式事件前置，逐回合变动的时钟殿后


def test_deliberation_retry_messages_embed_refusal(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    text = _text(deliberation_messages(state, context, refused="作为AI，我拒绝扮演。"))
    assert "纠偏" in text
    assert "作为AI，我拒绝扮演。" in text


def test_deliberation_repeat_retry_messages_embed_stale_plan(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    text = _text(deliberation_messages(state, context, repeat_refused="看向她。问她想吃什么。"))
    assert "纠偏" in text
    assert "看向她。问她想吃什么。" in text


def test_director_prompt_carries_all_goal_trees(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    text = _text(director_messages(state, [], act_above=70))
    assert "各角色目标树" in text
    assert "子甲：甲的子目标。" in text  # 子目标级信息进入导演评估，progress 可评到子节点
    assert "主线「目标乙」" in text
    assert "逐字取自其中的 main 或子目标 id" in text


def test_protected_goal_markers_reach_director_and_character_prompts(
    world_config: WorldConfig,
) -> None:
    state = initial_state(world_config)
    state.characters["甲"].goal_invincible = True

    director = _text(director_messages(state, [], act_above=70))
    assert "- 甲\n  - 目标受保护：不可失败/搁置" in director
    assert "乙\n" in director  # 未受保护的乙仍按普通格式渲染

    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    thought = _text(deliberation_messages(state, context))
    assert "目标特性：不可失败或搁置，只能推进或达成。" in thought


def test_changes_menu_never_offers_roster_spawns(world_config: WorldConfig) -> None:
    open_world = world_config.model_copy(
        update={
            "dynamics": DynamicsSettings(
                max_characters=None, max_locations=None, max_items=None, item_lifecycle=False
            )
        }
    )
    text = changes_menu(initial_state(open_world))
    # 封闭世界：名册与地图对模型封闭，提取菜单永不出现角色/地点增退条目。
    assert "spawn_character" not in text
    assert "retire_character" not in text
    assert "spawn_location" not in text
    assert "spawn_item" not in text  # 物品生命周期关闭时菜单不含物品增删
    assert "set_attribute" in text
    assert "move" in text
    assert "update_goal" not in text


def test_director_prompt_judges_by_evidence_and_renders_pending(
    world_config: WorldConfig,
) -> None:
    state = initial_state(world_config)
    pending = (
        PendingResolution(name="甲", node="main", reason="exhausted"),
        PendingResolution(name="乙", node="main", reason="stalled"),
    )
    text = _text(director_messages(state, [], act_above=70, pending=pending))
    assert "score" not in text  # 判定无分数：只有 status 与证据 note
    assert "### 待收口（本轮必答）" in text
    assert "甲｜main｜路径耗尽" in text
    assert "乙｜main｜久悬" in text
    assert "在 `note` 中引用那条事件" in text  # completed 必须引证据
    plain = _text(director_messages(state, [], act_above=70))
    assert "### 待收口（本轮必答）\n（无）" in plain


def test_director_prompt_carries_intent_alignment_and_story_brief(
    world_config: WorldConfig,
) -> None:
    state = initial_state(world_config)
    state.story = StoryBrief(arc="两件事在同一张桌上同时发生。", casting={"甲": "先试探再表态。"})
    state.characters["甲"].standing = StandingIntention(
        text="甲试探乙。",
        targets=[],
        born=Minutes(0),
        horizon=Minutes(20),
        from_player=False,
    )
    state.characters["乙"].standing = StandingIntention(
        text="乙按玩家说的做。",
        targets=[],
        born=Minutes(0),
        horizon=Minutes(20),
        from_player=True,
    )
    text = _text(director_messages(state, [], act_above=70))
    assert "### 当前意图（对照目标树判断是否朝目标推进）" in text
    assert "- 甲：甲试探乙。" in text
    assert "- 乙：（玩家注入的意图，不判对齐）" in text  # 玩家意图不判
    assert "### 剧情简报" in text
    assert "两件事在同一张桌上同时发生。" in text  # 脊柱供判定与张力参考
    assert "先试探再表态。" in text
    assert "不得复述进 progress 的 note" in text  # 简报不得从 note 外泄
    assert '"corrections"' in text  # 输出结构含纠偏字段


def test_deliberation_gets_rethink_signal_without_director_text(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    assert "### 纠偏（导演指令）" not in _text(deliberation_messages(state, context))
    corrected = _text(deliberation_messages(state, context, director_directive="翻查台账。"))
    assert "### 纠偏（导演指令）" in corrected
    assert "翻查台账。" not in corrected


def test_prompts_carry_human_first_character_rule(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    thought = _text(deliberation_messages(state, context))
    assert "不要复述记忆或人设" in thought
    assert "不预设他人反应和成败" in thought


def test_storyteller_block_reaches_thought_and_director(
    world_config: WorldConfig,
) -> None:
    with_teller = world_config.model_copy(
        update={"storyteller": StorytellerCard(name="冷面史官", tendency="克制冷峻，少反转。")}
    )
    state = initial_state(with_teller)
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    thought = _text(deliberation_messages(state, context))
    director = _text(director_messages(state, [], act_above=70))
    for text in (thought, director):
        assert "### 讲述者" in text
        assert "冷面史官" in text
        assert "克制冷峻，少反转。" in text


def test_director_prompt_carries_tension_baseline_and_threshold(
    world_config: WorldConfig,
) -> None:
    state = initial_state(world_config)
    first = _text(director_messages(state, [], act_above=65))
    assert "当张力 ≥ 65 时视为局势紧绷" in first  # 行动阈值进入提示词，热局必须给出实质判定
    assert "本次为首次评估" in first
    state.last_tension = 58
    again = _text(director_messages(state, [], act_above=65))
    assert "上次评估张力 58" in again  # 张力基线进入提示词，评估有趋势可依


def test_worldview_statement_reaches_character_prompts(
    world_config: WorldConfig,
) -> None:
    with_view = world_config.model_copy(update={"worldview": Worldview(statement="武侠夜话。")})
    view_state = initial_state(with_view)
    context = CharacterContext(character=view_state.characters["甲"], visible_events=[])
    thought = _text(deliberation_messages(view_state, context))
    assert "武侠夜话。" in thought
    assert "### 世界设定" in thought


def test_corpus_loaders_fail_fast() -> None:
    with pytest.raises(RuntimeError, match="语料文件缺失"):
        _ = corpus.load_text("nonexistent.md")
    with pytest.raises(KeyError):
        _ = corpus.render("roles/director.md")  # 缺 $preamble：substitute 拒绝静默缺键


def test_recent_beat_replays_in_full_older_events_clipped(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    state.step = 5
    long_result = "甲把手伸过桌面按住乙的手背，指节压着不松。" * 6
    recent = WorldEvent(
        start=Minutes(50),
        end=None,
        step=5,
        kind="action",
        owner_name="甲",
        intention="按住",
        result=long_result,
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id="room",
        influenced_names=["乙"],
        visibility="public",
        propagation="normal",
        goal_node=None,
        present_names=["甲", "乙"],
        nearby_names=[],
    )
    older = recent.model_copy(update={"start": Minutes(10), "step": 3})
    character = state.characters["甲"]
    context = CharacterContext(character=character, visible_events=[older, recent])
    text = _text(deliberation_messages(state, context))
    assert long_result in text
    assert long_result[:80] + "…" in text


def test_changes_menu_never_offers_spawn_location(world_config: WorldConfig) -> None:
    assert '- {"kind": "spawn_location"' not in changes_menu(initial_state(world_config))


def test_changes_menu_offers_scene_description_rewrite(world_config: WorldConfig) -> None:
    text = changes_menu(initial_state(world_config))
    assert '"attribute": "description"' in text  # 场景描述改写走 set_attribute 准入门
    assert "仅当本轮叙事实质改变了该地点的陈设或环境时使用" in text


# ---------------------------------------------------------------------------
# 感知路由：邻接 loud 渲染前缀与改写后的场景隔离句
# ---------------------------------------------------------------------------


def _loud_boom(location: str = "hall") -> WorldEvent:
    """构造一条发生在邻接场景的 loud 环境事件，供感知路由测试使用。"""
    return WorldEvent(
        start=Minutes(0),
        end=None,
        step=1,
        kind="environment",
        owner_name=None,
        intention="一声巨响",
        result="玻璃碎了一地。",
        prose=None,
        effects=[],
        lines=[],
        speakers=[],
        location_id=location,
        influenced_names=[],
        visibility="public",
        propagation="loud",
        goal_node=None,
        present_names=[],
        nearby_names=["甲"],
    )


def test_deliberation_renders_adjacent_loud_with_prefix(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    state.locations["room"].neighbors = ["hall"]
    context = CharacterContext(character=state.characters["甲"], visible_events=[_loud_boom()])
    text = _text(deliberation_messages(state, context))
    assert "（隔处传来）" in text  # 观看者邻接集合进入渲染
    assert "玻璃碎了一地。" in text


def test_item_privacy_observer_cannot_see_private_attrs(world_config: WorldConfig) -> None:
    from world_engine.state import ItemState  # noqa: PLC0415 — 测试自包含局部依赖

    state = initial_state(world_config)

    state.items["宝箱"] = ItemState(
        name="宝箱",
        location_id="room",
        holder="乙",
        container=None,
        attributes={"状态": "扣着", "私密/内容": "金币与珠宝", "私密/暗格": "龙骨印章"},
    )
    context = CharacterContext(character=state.characters["甲"], visible_events=[])
    text = _text(deliberation_messages(state, context))
    assert "扣着" in text  # 公开属性可见
    assert "金币与珠宝" not in text  # 乙的私密属性不可见
    assert "龙骨印章" not in text  # 乙的暗格不可见
    # 持有者自己的想法提示词能看到全部
    own_context = CharacterContext(character=state.characters["乙"], visible_events=[])
    own_text = _text(deliberation_messages(state, own_context))
    assert "金币与珠宝" in own_text  # 自己的私密属性可见
    assert "龙骨印章" in own_text


def test_background_survives_recent_window_without_leaking(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    person = state.characters["甲"]
    person.card = person.card.model_copy(update={"memories": ["我答应替她保密。"]})
    person.memories = [
        MemoryEntry(t=Minutes(i), text=f"第{i}件事。", source_ids=()) for i in range(16)
    ]
    for who in ("甲", "乙"):
        prompt = _text(deliberation_messages(state, CharacterContext(state.characters[who], [])))
        assert ("我答应替她保密。" in prompt) == (who == "甲")


def test_global_director_notes_never_feed_actor(world_config: WorldConfig) -> None:
    state = initial_state(world_config)
    person = state.characters["甲"]
    person.goal_tree = GoalTree(
        main=MainGoal(text="等候。", note="乙在隔壁拆信。"),
        subs=[SubGoal(id="查看", text="等信。", check=_CHECK, note="乙看过密函。")],
    )
    private = _text(deliberation_messages(state, CharacterContext(person, [])))
    director = _text(director_messages(state, [], 70))
    for note in ("乙在隔壁拆信。", "乙看过密函。"):
        assert note not in private
        assert note in director
