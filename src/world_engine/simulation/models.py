"""场景裁决与展示正文的独立协议。"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from world_engine.schemas import (  # noqa: TC001  # pydantic needs this at runtime for field building
    SceneChange,
)
from world_engine.schemas import (
    Speech as Speech,  # noqa: PLC0414, TC001 — 公共导出。
)


class _Output(BaseModel):
    """LLM 输出模型的公共基类（不可变且禁止额外字段）。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class SceneDecision(_Output):
    """先决定谁说了什么和实际发生的变更，不接受自由格式的结果正文。"""

    time_passed_minutes: int = Field(ge=0)
    lines: list[Speech]
    changes: list[SceneChange]


class SimulateOutput(_Output):
    """给读者的展示文本，不作世界事实。"""

    narrative: str = Field(pattern=r"\S")
