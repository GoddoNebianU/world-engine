"""运行期日志配置：同时输出到终端（Rich 格式化）与存档目录下的日志文件。"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from rich.logging import RichHandler

if TYPE_CHECKING:
    from pathlib import Path


def setup_logging(log_path: Path) -> None:
    """初始化 ``world_engine`` 日志器；在同一进程内重复调用会自动跳过。"""
    logger = logging.getLogger("world_engine")
    if logger.handlers:
        return
    logger.setLevel(logging.DEBUG)
    console = RichHandler(rich_tracebacks=True, show_path=False, markup=False)
    console.setLevel(logging.INFO)
    logger.addHandler(console)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(os.getenv("WORLD_ENGINE_LOG_LEVEL", "DEBUG").upper())
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(file_handler)
