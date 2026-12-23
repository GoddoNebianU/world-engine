"""文件系统持久化：每个实体对应一个可编辑的 JSON 文件，支持原子写入与只追加事件流。

存档目录本身就是玩家可直接编辑的界面：所有世界状态均保存为 UTF-8 JSON 文件，
在暂停间隙手动修改后，``resume`` 会直接按最新文件内容恢复世界。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, ClassVar, Final, override

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from world_engine.events import EventLog, event_visible_to
from world_engine.schemas import (  # pydantic builds fields from these at runtime
    StoryBrief,
    StorytellerCard,
    WorldLimits,
    WorldPolicies,
    WorldTimer,
    WorldTrigger,
    Worldview,
)
from world_engine.state import CharacterState, ItemState, LocationState, Minutes, WorldState

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

_GITIGNORE: Final[str] = "run.log\n*.tmp\n"
_GIT_IDENTITY: Final[tuple[str, ...]] = (
    "-c",
    "user.name=world-engine",
    "-c",
    "user.email=world-engine@localhost",
)


class RunMeta(BaseModel):
    """保存在存档根目录下的运行元信息。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    run_name: str
    config_path: str
    created_at: str
    steps: int = 0


class _WorldFile(BaseModel):
    """世界快照的全局标量部分；各角色、地点与物品保存在各自独立的文件中。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    clock: Minutes
    day_start_minutes: int = Field(ge=0, le=24 * 60 - 1)
    step: int = Field(ge=0)
    worldview: Worldview | None = None
    storyteller: StorytellerCard | None = None
    relations: dict[str, str] = Field(default_factory=dict)
    limits: WorldLimits = Field(default_factory=WorldLimits)
    policies: WorldPolicies = Field(default_factory=WorldPolicies)
    last_tension: int | None = Field(default=None, ge=0, le=100)
    timers: list[WorldTimer] = Field(default_factory=list)
    world_triggers: list[WorldTrigger] = Field(default_factory=list)
    story: StoryBrief | None = None


class _ItemsFile(BaseModel):
    """保存全部物品状态的单个 JSON 文件模型。"""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    items: list[ItemState] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class StoreError(Exception):
    """存档目录缺失、内容损坏或无法创建时抛出的异常。"""

    path: Path
    detail: str

    @override
    def __str__(self) -> str:
        return f"存档错误（{self.path}）：{self.detail}"


class RunStore:
    """按实体拆分的原子快照存储；事件流以 JSONL 格式只追加写入。"""

    def __init__(self, root: Path) -> None:
        """绑定到指定的存档根目录（已存在或即将创建）。"""
        self._root: Path = root
        self._characters_dir: Path = root / "characters"
        self._locations_dir: Path = root / "locations"
        self._retired_dir: Path = root / "retired" / "locations"
        self._retired_characters_dir: Path = root / "retired" / "characters"

    @classmethod
    def create(cls, saves_root: Path, run_name: str) -> RunStore:
        """创建新的空存档目录；若同名存档已存在则报错拒绝覆盖。"""
        root = saves_root / run_name
        if root.exists():
            raise StoreError(root, "同名存档已存在")
        store = cls(root)
        for directory in (
            store._characters_dir,
            store._locations_dir,
            store._retired_dir,
            store._retired_characters_dir,
        ):
            directory.mkdir(parents=True)
        # 事件流文件从一开始就存在：首拍未产出任何事件时被中断的存档也能正常续跑。
        _ = (root / "events.jsonl").touch()
        _write_gitignore(root)
        _ = _git(root, "init", "-q")
        return store

    @classmethod
    def open(cls, saves_root: Path, run_name: str) -> RunStore:
        """打开已有存档目录；若核心文件缺失则抛出 ``StoreError``。

        ``events.jsonl`` 允许缺失：在首个事件产生前被中断的旧存档没有该文件，
        按空事件流恢复即可继续运行。旧存档首次打开时会补建 git 仓库。
        """
        root = saves_root / run_name
        for required in ("meta.json", "world.json"):
            if not (root / required).exists():
                raise StoreError(root / required, "存档文件缺失")
        if not (root / ".git").exists():
            _write_gitignore(root)
            _ = _git(root, "init", "-q")
        return cls(root)

    def save_meta(self, meta: RunMeta) -> None:
        """保存运行元信息。"""
        _atomic_write(self._root / "meta.json", _render(meta))

    def load_meta(self) -> RunMeta:
        """读取运行元信息。"""
        return _load_model(self._root / "meta.json", RunMeta)

    def persist_state(self, state: WorldState) -> None:
        """以原子方式更新世界全局文件与所有实体文件。"""
        world = _WorldFile(
            clock=state.clock,
            day_start_minutes=state.day_start_minutes,
            step=state.step,
            worldview=state.worldview,
            storyteller=state.storyteller,
            relations=dict(state.relations),
            limits=state.limits,
            policies=state.policies,
            last_tension=state.last_tension,
            timers=list(state.timers),
            world_triggers=list(state.world_triggers),
            story=state.story,
        )
        _atomic_write(self._root / "world.json", _render(world))
        items_file = _ItemsFile(items=list(state.items.values()))
        _atomic_write(self._root / "items.json", _render(items_file))
        _persist_entities(self._characters_dir, state.characters.values(), _character_key)
        _prune_stale(self._characters_dir, set(state.characters))
        _persist_entities(
            self._retired_characters_dir, state.retired_characters.values(), _character_key
        )
        _persist_entities(self._locations_dir, state.locations.values(), _location_key)
        _prune_stale(self._locations_dir, set(state.locations))
        _persist_entities(self._retired_dir, state.retired_locations.values(), _location_key)

    def load_state(self) -> WorldState:
        """从存档目录中的各个文件重建世界状态快照；若文件损坏会指明具体文件名。"""
        world_path = self._root / "world.json"
        world = _load_model(world_path, _WorldFile)
        characters = _load_entities(self._characters_dir, CharacterState, _character_key)
        retired_characters = _load_entities(
            self._retired_characters_dir, CharacterState, _character_key
        )
        locations = _load_entities(self._locations_dir, LocationState, _location_key)
        retired = _load_entities(self._retired_dir, LocationState, _location_key)
        items_file = _load_model(self._root / "items.json", _ItemsFile)
        items = {item.name: item for item in items_file.items}
        state = WorldState(
            clock=world.clock,
            day_start_minutes=world.day_start_minutes,
            step=world.step,
            worldview=world.worldview,
            storyteller=world.storyteller,
            relations=dict(world.relations),
            limits=world.limits,
            policies=world.policies,
            last_tension=world.last_tension,
            locations=locations,
            retired_locations=retired,
            characters=characters,
            retired_characters=retired_characters,
            items=items,
            timers=world.timers,
            world_triggers=world.world_triggers,
            story=world.story,
        )
        self._check_cross_references(state)
        for item in state.items.values():
            if item.container is None:
                continue
            try:
                _ = state.container_chain(item.name)
            except ValueError as err:
                raise StoreError(self._root, str(err)) from err
            parent = state.items[item.container]
            if (parent.location_id, parent.holder) != (item.location_id, item.holder):
                raise StoreError(self._root, f"{item.name} 与容器位置或持有人不符")
        self._check_memory_sources(state)
        return state

    def _check_memory_sources(self, state: WorldState) -> None:
        """读档时拒绝引用不存在或当时无权感知的事件。旧记忆没有来源时保持兼容。"""
        records = list(self.load_events())
        for person in (*state.characters.values(), *state.retired_characters.values()):
            for entry in person.memories:
                for number in entry.source_ids:
                    if not (1 <= number <= len(records)) or not event_visible_to(
                        records[number - 1], person.name, person.location_id
                    ):
                        raise StoreError(
                            self._root, f"{person.name} 的记忆来源无效或不可见：{number}"
                        )

    def _check_cross_references(self, state: WorldState) -> None:
        problems = [
            f"characters/{character.card.name}.json 指向未知地点 {character.location_id}"
            for character in state.characters.values()
            if character.location_id not in state.locations
        ]
        problems.extend(
            f"items.json 中 {item.name} 指向未知地点 {item.location_id}"
            for item in state.items.values()
            if item.location_id not in state.locations
        )
        problems.extend(
            f"items.json 中 {item.name} 指向未知持有者 {item.holder}"
            for item in state.items.values()
            if item.holder is not None and item.holder not in state.characters
        )
        problems.extend(
            f"world.json 定时器指向未知地点 {timer.location_id}"
            for timer in state.timers
            if timer.location_id not in state.locations
        )
        problems.extend(
            f"地点 {subject} 同时出现在 locations/ 与 retired/locations/"
            for subject in state.locations
            if subject in state.retired_locations
        )
        problems.extend(
            f"角色 {name} 同时出现在 characters/ 与 retired/characters/"
            for name in state.characters
            if name in state.retired_characters
        )
        if problems:
            raise StoreError(self._root, "；".join(problems))

    def flush_events(self, events: EventLog) -> int:
        """将尚未落盘的新事件追加写入 ``events.jsonl``。"""
        path = self._root / "events.jsonl"
        if not path.exists():
            _ = path.touch()
        return events.flush(path)

    def commit(self, message: str) -> None:
        """把当前存档的全部变更提交到本地 git 仓库；没有变更时直接跳过。"""
        _ = _git(self._root, "add", "-A")
        changed = _git(self._root, "diff", "--cached", "--quiet", check=False)
        if changed.returncode == 0:
            return
        if changed.returncode != 1:
            detail = (changed.stderr or changed.stdout).strip()
            raise StoreError(self._root, f"git diff 失败：{detail}")
        _ = _git(self._root, *_GIT_IDENTITY, "commit", "-q", "-m", message)

    def write_failure(self, error: BaseException, *, step: int, clock: int) -> None:
        """记录导致本局终止的异常，供失败后直接查看完整现场。"""
        record = {
            "step": step,
            "clock": clock,
            "type": type(error).__name__,
            "stage": getattr(error, "stage", None),
            "detail": str(error),
            "traceback": "".join(traceback.format_exception(error)),
            "at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        }
        _atomic_write(self._root / "failure.json", json.dumps(record, ensure_ascii=False, indent=2))

    def clear_failure(self) -> None:
        """删除上一次失败留下的现场记录。"""
        (self._root / "failure.json").unlink(missing_ok=True)

    def load_events(self) -> EventLog:
        """读取完整的历史事件流；旧存档缺少 ``events.jsonl`` 时按空事件流处理。"""
        path = self._root / "events.jsonl"
        if not path.exists():
            return EventLog()
        try:
            return EventLog.load(path)
        except OSError as err:
            raise StoreError(path, f"无法读取：{err}") from err
        except ValidationError as err:
            raise StoreError(path, f"事件结构不合法：{err}") from err


def _character_key(character: CharacterState) -> str:
    return character.card.name


def _location_key(location: LocationState) -> str:
    return location.id


def _render(model: BaseModel) -> str:
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False, indent=2)


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    _ = tmp.write_text(text, encoding="utf-8")
    _ = tmp.replace(path)


def _load_model[M: BaseModel](path: Path, model: type[M]) -> M:
    try:
        return model.model_validate_json(path.read_text("utf-8"))
    except OSError as err:
        raise StoreError(path, f"无法读取：{err}") from err
    except ValidationError as err:
        raise StoreError(path, f"结构不合法：{err}") from err


def _load_entities[M: BaseModel](
    directory: Path,
    model: type[M],
    key_of: Callable[[M], str],
) -> dict[str, M]:
    if not directory.exists():
        return {}
    loaded: dict[str, M] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            data = _JSON_OBJECT.validate_json(path.read_text("utf-8"))
            instance = model.model_validate(data)
        except OSError as err:
            raise StoreError(path, f"无法读取：{err}") from err
        except ValidationError as err:
            raise StoreError(path, f"结构不合法：{err}") from err
        loaded[key_of(instance)] = instance
    return loaded


_JSON_OBJECT: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])


def _persist_entities[M: BaseModel](
    directory: Path, models: Iterable[M], key_of: Callable[[M], str]
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for model in models:
        _atomic_write(directory / f"{key_of(model)}.json", _render(model))


def _prune_stale(directory: Path, keep: set[str]) -> None:
    """删除目录中已不在在场列表里的旧实体文件，使退场变更在落盘时同步生效。"""
    for path in directory.glob("*.json"):
        if path.stem not in keep:
            _ = path.unlink()


def _write_gitignore(root: Path) -> None:
    path = root / ".gitignore"
    if not path.exists():
        _ = path.write_text(_GITIGNORE, encoding="utf-8")


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    executable = shutil.which("git")
    if executable is None:
        raise StoreError(root, "未找到 git 可执行文件")
    try:
        result = subprocess.run(  # noqa: S603 — 参数全部由本模块固定，不接收外部输入
            [executable, "-C", str(root), *args],
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError as err:
        raise StoreError(root, f"无法执行 git：{err}") from err
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise StoreError(root, f"git {' '.join(args)} 失败：{detail}")
    return result
