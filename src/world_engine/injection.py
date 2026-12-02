"""玩家意图注入结果的数据类型定义。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Injected:
    """玩家为指定角色注入的行动意图已被接收。"""

    name: str


@dataclass(frozen=True, slots=True)
class UnknownCharacter:
    """玩家指定的角色名称不在当前在场角色名册中。"""

    name: str


type InjectOutcome = Injected | UnknownCharacter
