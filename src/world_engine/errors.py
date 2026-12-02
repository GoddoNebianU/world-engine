"""引擎运行期异常：任一阶段无法继续时统一抛出，由命令行入口终止本局。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override


@dataclass(frozen=True, slots=True)
class EngineAbortedError(Exception):
    """某个运行阶段无法继续，整局应立即终止。"""

    stage: str
    detail: str

    @override
    def __str__(self) -> str:
        return f"[{self.stage}] {self.detail}"


def first_error(group: BaseExceptionGroup[BaseException]) -> BaseException:
    """取出异常组中的第一个叶子异常，还原 anyio 任务组掩盖的原始错误。"""
    for error in group.exceptions:
        if isinstance(error, BaseExceptionGroup):
            return first_error(cast("BaseExceptionGroup[BaseException]", error))
        return error
    return group
