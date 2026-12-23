"""测试共用的 pytest 夹具：最小化的世界配置与确定性 LLM 替身。"""

from __future__ import annotations

import pytest

from tests.fakes import FakeLLM
from world_engine.config import (
    CharacterSpec,
    DirectorSettings,
    DynamicsSettings,
    ItemSpec,
    LocationSpec,
    MemorySettings,
    WorldConfig,
)
from world_engine.schemas import (
    CharacterCard,
    GoalTree,
    LocationCard,
    MainGoal,
    SpeechCheck,
    StoryPlan,
    StorytellerCard,
    SubGoal,
    Worldview,
)


@pytest.fixture
def world_config() -> WorldConfig:
    """提供最小世界配置：同处一室的两名角色、另一个房间，以及一件手持物品。"""
    return WorldConfig(
        name="测试世界",
        start_clock="21:20",
        max_steps=10,
        memory=MemorySettings(cap=40, condense_keep=5),
        director=DirectorSettings(every=1, act_above=70),
        dynamics=DynamicsSettings(
            max_characters=None, max_locations=None, max_items=None, item_lifecycle=True
        ),
        worldview=Worldview(statement="测试世界观。"),
        storyteller=StorytellerCard(name="测试讲述者", tendency="平稳推进。"),
        relations={},
        story=StoryPlan(arc="测试剧情。", timers=[], triggers=[], casting={}),
        locations=[
            LocationSpec(
                card=LocationCard(id="room", name="房间", description="一个安静的房间。"),
                neighbors=[],
                exits=["hall"],
            ),
            LocationSpec(
                card=LocationCard(id="hall", name="大厅", description="一个开阔的大厅。"),
                neighbors=[],
                exits=["room"],
            ),
        ],
        characters=[
            CharacterSpec(
                card=CharacterCard(name="甲", persona="测试角色甲。"),
                location_id="room",
                goal_tree=GoalTree(
                    main=MainGoal(text="目标甲"),
                    subs=[
                        SubGoal(
                            id="子甲",
                            text="甲的子目标。",
                            check=SpeechCheck(
                                speaker="甲",
                                audience="乙",
                                act="commit",
                                topic="问卷",
                                terms=["同意"],
                            ),
                        )
                    ],
                ),
                retirable=True,
                goal_invincible=False,
            ),
            CharacterSpec(
                card=CharacterCard(name="乙", persona="测试角色乙。"),
                location_id="room",
                goal_tree=GoalTree(main=MainGoal(text="目标乙")),
                retirable=True,
                goal_invincible=False,
            ),
        ],
        items=[ItemSpec(name="茶杯", location_id="room", holder="甲", attributes={"内容物": "茶"})],
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    """返回一个响应队列为空的全新 FakeLLM 实例。"""
    return FakeLLM()
