"""Typer 命令行入口的冒烟测试：帮助信息输出与错误退出码。"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from typer.testing import CliRunner

from world_engine.cli import app, build_llm_settings
from world_engine.config import LLMSettings
from world_engine.store import RunMeta

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_SCRIPT: dict[str, object] = {
    "start_clock": "08:00",
    "max_steps": 10,
    "worldview": {"statement": "测试世界观陈述。"},
    "storyteller": {
        "name": "故事讲述者",
        "tendency": "平稳推进，冲突由人物涌现。",
    },
    "relations": {},
    "memory": {"cap": 40, "condense_keep": 5},
    "director": {"every": 2, "act_above": 70},
    "dynamics": {
        "max_characters": 4,
        "max_locations": None,
        "max_items": None,
        "item_lifecycle": True,
    },
    "story": {"arc": "测试剧情脊柱。", "timers": [], "triggers": [], "casting": {}},
    "locations": [
        {
            "id": "room",
            "name": "房间",
            "description": "房间描述。",
            "attributes": {},
            "room": None,
            "neighbors": [],
            "exits": [],
        }
    ],
    "characters": [
        {
            "name": "甲",
            "persona": "甲的人设。",
            "speech_style": None,
            "traits": {},
            "memories": [],
            "location": "room",
            "goal": {
                "main": {"text": "测试主线", "close_on_subgoals": True},
                "steps": [
                    {
                        "text": "完成测试步骤。",
                        "check": {"kind": "depart", "subject": "甲"},
                    }
                ],
            },
            "retirable": True,
            "goal_invincible": False,
        }
    ],
    "items": [],
}


def _minimal_config(root: Path) -> Path:
    """写出最小可加载剧本 JSON 文件。"""
    path = root / "cfg.json"
    _ = path.write_text(json.dumps(_SCRIPT, ensure_ascii=False), encoding="utf-8")
    return path


def test_run_help_exits_zero() -> None:
    result = CliRunner().invoke(app, ["run", "--help"])
    assert result.exit_code == 0


def test_run_help_lists_llm_options() -> None:
    result = CliRunner().invoke(app, ["run", "--help"])
    for option in ("--base-url", "--model", "--light-model", "--reasoning-effort"):
        assert option in result.output


def test_llm_settings_fall_back_to_defaults() -> None:
    settings = build_llm_settings(
        base_url=None,
        model=None,
        light_model=None,
        reasoning_effort=None,
    )
    assert settings == LLMSettings()


def test_llm_settings_apply_overrides() -> None:
    settings = build_llm_settings(
        base_url="https://example.com/v1",
        model="main-model",
        light_model="light-model",
        reasoning_effort="high",
    )
    assert settings.base_url == "https://example.com/v1"
    assert settings.model == "main-model"
    assert settings.light_model == "light-model"
    assert settings.reasoning_effort == "high"


def test_llm_settings_treats_blank_effort_as_unset() -> None:
    settings = build_llm_settings(
        base_url=None,
        model=None,
        light_model=None,
        reasoning_effort="",
    )
    assert settings.reasoning_effort is None


def test_run_without_config_exits_with_usage_error() -> None:
    # click 的用法错误退出码是 2，区别于应用自身的 Exit(1)。
    result = CliRunner().invoke(app, ["run", "--steps", "1"])
    assert result.exit_code == 2
    assert "--config" in result.output


def test_run_with_malformed_config_exits_one(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    _ = bad.write_text("{", encoding="utf-8")
    result = CliRunner().invoke(app, ["run", "--config", str(bad)])
    assert result.exit_code == 1


def test_run_persists_absolute_config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # meta 先于引擎落盘：缺 API key 时退出 1，但 config_path 已按绝对路径记录。
    cfg = _minimal_config(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app, ["run", "--config", "cfg.json", "--steps", "1", "--save", "abs-run"]
    )

    assert result.exit_code == 1  # 缺 API key：客户端构建失败，引擎未起
    meta_path = tmp_path / "saves" / "abs-run" / "meta.json"
    meta = RunMeta.model_validate_json(meta_path.read_text("utf-8"))
    assert meta.config_path == str(cfg.resolve())  # 绝对路径：resume 不受 cwd 限制


def test_resume_missing_save_exits_one() -> None:
    result = CliRunner().invoke(app, ["resume", "no-such-save"])
    assert result.exit_code == 1
