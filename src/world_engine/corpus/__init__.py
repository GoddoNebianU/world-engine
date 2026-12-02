"""静态提示词语料包：所有 Markdown 语料文件统一通过 load_text 加载。

包内收录了全局规则、防跳戏规范与各角色的 system 提示词模板。本模块只负责读取与简单
模板插值，具体的提示词拼接由 world_engine.prompts 和 simulation 子模块负责。
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from string import Template

_DIR: Path = Path(__file__).resolve().parent


@cache
def load_text(name: str) -> str:
    """按 UTF-8 编码读取包内语料文件；若文件不存在则直接抛出异常并指明路径。"""
    path = _DIR / name
    try:
        return path.read_text("utf-8")
    except FileNotFoundError as err:
        msg = f"语料文件缺失：{path}"
        raise RuntimeError(msg) from err


def render(name: str, /, **fields: str) -> str:
    """加载语料文件并替换其中的 $var 占位符；缺少对应变量时直接抛出 KeyError。"""
    return Template(load_text(name)).substitute(fields)


HEAD: str = load_text("head.md")
META_BAN: str = load_text("meta_ban.md")
ANTI_DRAMATIZATION: str = load_text("anti_dramatization.md")
