"""供引擎集成测试共用的确定性 LLM 替身。"""

from __future__ import annotations

from collections import defaultdict
from typing import TypeVar, cast

from pydantic import BaseModel

from world_engine.llm import LLMFormatError, Messages
from world_engine.schemas import DirectorOutput

T = TypeVar("T", bound=BaseModel)


class FakeLLM:
    """按输出模型类型分桶、桶内先进先出的确定性 LLM 替身。"""

    def __init__(self, *, default_director: bool = True) -> None:
        """初始化空的响应队列与调用记录；默认给未预置的导演评估补一条空裁决。"""
        self._queue: dict[type[BaseModel], list[BaseModel]] = defaultdict(list)
        self._default_director: bool = default_director
        self.calls: list[type[BaseModel]] = []
        self.calls_with_messages: list[tuple[type[BaseModel], Messages]] = []

    def enqueue(self, response: BaseModel) -> None:
        """按实例所属模型类型，把预置响应排进对应队列末尾。"""
        self._queue[type(response)].append(response)

    async def complete(self, messages: Messages, schema: type[T]) -> T:
        """弹出并返回所请求模型类型队列里的下一条预置响应。"""
        self.calls.append(schema)
        self.calls_with_messages.append((schema, messages))
        if not self._queue[schema] and self._default_director and schema is DirectorOutput:
            return cast("T", DirectorOutput())
        if not self._queue[schema]:
            raise LLMFormatError(schema.__name__, "测试队列没有预置响应")
        response = self._queue[schema].pop(0)
        if not isinstance(response, schema):
            msg = f"队列中 {type(response).__name__} 与请求的 {schema.__name__} 不符"
            raise TypeError(msg)
        return response
