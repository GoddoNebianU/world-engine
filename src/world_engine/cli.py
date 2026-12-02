"""命令行入口：从剧本配置启动新模拟，或从已有存档继续运行。"""

from __future__ import annotations

import logging
import signal
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import anyio
import typer

from world_engine.config import ConfigError, LLMSettings, load_config
from world_engine.engine import Engine
from world_engine.errors import EngineAbortedError
from world_engine.injection import Injected, UnknownCharacter
from world_engine.llm import DeepSeekClient, MissingAPIKeyError
from world_engine.logging_setup import setup_logging
from world_engine.schemas import CharacterCard, LocationCard
from world_engine.state import Applied, Rejected
from world_engine.store import RunMeta, RunStore, StoreError

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType

app = typer.Typer(no_args_is_help=True, add_completion=False, help="多智能体世界模拟引擎")

SAVES_DIR: Final[Path] = Path("saves")


@app.command()
def run(  # noqa: PLR0913, PLR0917 — Typer 命令参数对应一组 CLI 选项
    config: Annotated[Path, typer.Option(help="剧本 JSON 文件路径（必填）")],
    steps: Annotated[int | None, typer.Option(min=1, help="运行回合数（默认按剧本配置）")] = None,
    save: Annotated[str | None, typer.Option(help="存档名称（默认按当前时间生成）")] = None,
    base_url: Annotated[
        str | None,
        typer.Option(envvar="OPENAI_BASE_URL", help="OpenAI 兼容接口地址"),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(envvar="WORLD_ENGINE_MODEL", help="主模型名称"),
    ] = None,
    light_model: Annotated[
        str | None,
        typer.Option(
            envvar="WORLD_ENGINE_LIGHT_MODEL",
            help="轻量任务模型名称（留空沿用主模型）",
        ),
    ] = None,
    reasoning_effort: Annotated[
        str | None,
        typer.Option(
            envvar="WORLD_ENGINE_REASONING_EFFORT",
            help="主模型推理档位，如 low/medium/high；留空不发送",
        ),
    ] = None,
    *,
    forever: Annotated[bool, typer.Option("--forever", help="持续运行，直到手动中断")] = False,
    interactive: Annotated[
        bool, typer.Option("--interactive/--batch", help="是否在每回合结束后等待玩家输入指令")
    ] = False,
) -> None:
    """从剧本配置启动一场新的模拟。"""
    run_name = save or datetime.now(tz=UTC).astimezone().strftime("run-%Y%m%d-%H%M%S")
    try:
        world = load_config(config)
        store = RunStore.create(SAVES_DIR, run_name)
    except (ConfigError, StoreError) as err:
        typer.secho(str(err), fg=typer.colors.RED)
        raise typer.Exit(1) from err
    setup_logging(SAVES_DIR / run_name / "run.log")
    store.save_meta(
        RunMeta(
            run_name=run_name,
            config_path=str(config.resolve()),  # 保存绝对路径，确保在任意工作目录下都能 resume
            created_at=datetime.now(tz=UTC).isoformat(timespec="seconds"),
        )
    )
    settings = build_llm_settings(
        base_url=base_url,
        model=model,
        light_model=light_model,
        reasoning_effort=reasoning_effort,
    )
    engine = Engine(world, _client(settings), store)
    _drive(engine, steps, forever=forever, after_step=_interactive_prompt if interactive else None)
    typer.secho(f"跑完了。存档在 {SAVES_DIR / run_name}", fg=typer.colors.GREEN)


@app.command()
def resume(  # noqa: PLR0913, PLR0917 — Typer 命令参数对应一组 CLI 选项
    save: Annotated[str, typer.Argument(help="存档名称")],
    steps: Annotated[int | None, typer.Option(min=1, help="继续运行的回合数")] = None,
    base_url: Annotated[
        str | None,
        typer.Option(envvar="OPENAI_BASE_URL", help="OpenAI 兼容接口地址"),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(envvar="WORLD_ENGINE_MODEL", help="主模型名称"),
    ] = None,
    light_model: Annotated[
        str | None,
        typer.Option(
            envvar="WORLD_ENGINE_LIGHT_MODEL",
            help="轻量任务模型名称（留空沿用主模型）",
        ),
    ] = None,
    reasoning_effort: Annotated[
        str | None,
        typer.Option(
            envvar="WORLD_ENGINE_REASONING_EFFORT",
            help="主模型推理档位，如 low/medium/high；留空不发送",
        ),
    ] = None,
    *,
    forever: Annotated[bool, typer.Option("--forever", help="持续运行，直到手动中断")] = False,
    interactive: Annotated[
        bool, typer.Option("--interactive/--batch", help="是否在每回合结束后等待玩家输入指令")
    ] = False,
) -> None:
    """从已有存档继续运行模拟。"""
    try:
        store = RunStore.open(SAVES_DIR, save)
        meta = store.load_meta()
        world = load_config(Path(meta.config_path))
    except (ConfigError, StoreError) as err:
        typer.secho(str(err), fg=typer.colors.RED)
        raise typer.Exit(1) from err
    setup_logging(SAVES_DIR / save / "run.log")
    settings = build_llm_settings(
        base_url=base_url,
        model=model,
        light_model=light_model,
        reasoning_effort=reasoning_effort,
    )
    engine = Engine.resume(world, _client(settings), store)
    _drive(engine, steps, forever=forever, after_step=_interactive_prompt if interactive else None)
    typer.secho(f"跑完了。存档在 {SAVES_DIR / save}", fg=typer.colors.GREEN)


def _drive(
    engine: Engine,
    steps: int | None,
    *,
    forever: bool,
    after_step: Callable[[Engine], str | None] | None,
) -> None:
    """运行引擎主循环，捕获 Ctrl-C 并安全退出以便后续恢复。"""

    async def _main() -> None:
        await engine.run(steps, forever=forever, after_step=after_step)

    # 显式注册 SIGINT 处理器，避免异步事件循环吞掉中断信号。
    def _interrupt(_signum: int, _frame: FrameType | None) -> None:
        raise KeyboardInterrupt

    previous = signal.getsignal(signal.SIGINT)
    _ = signal.signal(signal.SIGINT, _interrupt)
    try:
        anyio.run(_main)
    except (EngineAbortedError, StoreError, OSError) as err:
        logging.getLogger("world_engine").exception("运行终止")
        typer.secho(f"运行终止：{err}", fg=typer.colors.RED)
        raise typer.Exit(1) from err
    except KeyboardInterrupt:
        persisted = engine.persisted_step
        logging.getLogger("world_engine").warning(
            "收到中断信号：第 %d 步已完整保存，未完成的当前回合已丢弃", persisted
        )
        typer.secho(
            f"已中断：第 {persisted} 步已保存，可用 `world-engine resume <存档名>` 继续。",
            fg=typer.colors.YELLOW,
        )
    finally:
        _ = signal.signal(signal.SIGINT, previous)


def build_llm_settings(
    *,
    base_url: str | None,
    model: str | None,
    light_model: str | None,
    reasoning_effort: str | None,
) -> LLMSettings:
    """把 CLI 与环境变量的覆盖值叠加到默认模型配置上。"""
    defaults = LLMSettings()
    return LLMSettings(
        base_url=base_url or defaults.base_url,
        model=model or defaults.model,
        light_model=light_model if light_model is not None else defaults.light_model,
        reasoning_effort=reasoning_effort or None,
    )


def _client(settings: LLMSettings) -> DeepSeekClient:
    try:
        return DeepSeekClient(settings)
    except MissingAPIKeyError as err:
        typer.secho(str(err), fg=typer.colors.RED)
        raise typer.Exit(1) from err


def _interactive_prompt(engine: Engine) -> str | None:
    hint = (
        "回车=继续｜q=保存退出｜『角色名: 意图』注入｜"
        "+角色:名:人设:主线:地点｜+地点:id:名:描述｜-角色:名｜-地点:id｜-物品:名 > "
    )
    while True:
        line = input(hint).strip()
        if line == "q":
            return "quit"
        if not line:
            return None
        if line.startswith(("+", "-")):
            _apply_verb(engine, line)
            continue
        name, sep, intention = line.partition("：")
        if not sep:
            name, sep, intention = line.partition(":")
        if not sep or not intention.strip():
            typer.echo("写成『角色名: 意图』就行，或直接回车继续")
            continue
        match engine.inject(name.strip(), intention.strip()):
            case Injected(name=injected):
                typer.echo(f"已注入 {injected} 的意图")
                return None
            case UnknownCharacter(name=unknown):
                typer.echo(
                    f"没有「{unknown}」这个角色，现有：{'、'.join(engine.state().characters)}"
                )


_VERB_USAGE: Final[dict[str, str]] = {
    "+角色": "+角色:名:人设:主线:地点",
    "+地点": "+地点:id:名:描述",
    "-角色": "-角色:名",
    "-地点": "-地点:id",
    "-物品": "-物品:名",
}


def _apply_verb(engine: Engine, line: str) -> None:
    parts = [part.strip() for part in line.split("：")]
    verb = parts[0] if parts else ""
    usage = _VERB_USAGE.get(verb)
    if usage is None:
        typer.echo(f"没有「{verb}」这个动作，可用：{'、'.join(_VERB_USAGE)}")
        return
    if len(parts) != usage.count("：") + 1:
        typer.echo(f"写法不对，照这个样子：{usage}")
        return
    outcome: Applied | Rejected
    if verb == "+角色":
        outcome = engine.add_character(
            CharacterCard(name=parts[1], persona=parts[2]),
            location=parts[4],
            mainline=parts[3],
        )
    elif verb == "+地点":
        outcome = engine.add_location(
            LocationCard(id=parts[1], name=parts[2], description=parts[3])
        )
    elif verb == "-角色":
        outcome = engine.retire_character(parts[1])
    elif verb == "-地点":
        outcome = engine.retire_location(parts[1])
    else:
        outcome = engine.remove_item(parts[1])
    if isinstance(outcome, Rejected):
        typer.echo(f"没办成：{outcome.reason}")
    else:
        typer.echo(f"已生效：{outcome.summary}")


def main() -> None:
    """命令行程序主入口。"""
    app()
