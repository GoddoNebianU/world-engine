"""模拟管线的 LLM 输出数据模型：包含场景叙事、合规审校与状态提取。"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from world_engine.schemas import (  # noqa: TC001  # pydantic needs this at runtime for field building
    StateChange,
)


class _Output(BaseModel):
    """LLM 输出模型的公共基类（不可变且禁止额外字段）。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class SimulateOutput(_Output):
    """单次场景叙事合成的输出结果：一段不少于 500 字的完整叙事正文。"""

    narrative: str = Field(min_length=500)


class ExtractOutput(_Output):
    """状态提取的输出结果：从叙事正文中提取的经过时长与结构化状态变更列表。"""

    time_passed_minutes: int = Field(ge=0)
    changes: list[StateChange] = Field(default_factory=list)


class ReviewVerdict(_Output):
    """叙事审校结果：``clean=True`` 表示合规，否则必须在 ``violations`` 列出违规项。"""

    clean: bool
    violations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_violations_present(self) -> ReviewVerdict:
        """当判定为不合规时，必须提供具体的违规说明。"""
        if not self.clean and not self.violations:
            msg = "非 clean 判决必须列出违规"
            raise ValueError(msg)
        return self
