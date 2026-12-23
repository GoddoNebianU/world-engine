# `tests/` 测试套件导览

本目录为完全离线的确定性单元测试套件；全局编码规范请参阅项目根目录下的 `AGENTS.md`。

## 确定性测试机制（`fakes.py` 中的 `FakeLLM`）

- **按 Schema 类型分桶的先进先出（FIFO）队列**：调用 `enqueue(DeliberationOutput(...))` 预置的响应，只会被 `complete(..., DeliberationOutput)` 消费；如果对应的桶为空，会直接抛出 `LLMFormatError`（测试中不预置响应即代表故意模拟调用失败）；`DirectorOutput` 例外：桶为空时返回空裁决，可通过 `FakeLLM(default_director=False)` 关闭；若入队类型不匹配则会抛出 `TypeError`。
- **无内部挂起的原子调用**：`complete` 虽然是 `async` 方法，但**内部没有任何 `await` 挂起点**，因此每次调用都会原子化完成，队列的消费顺序严格等于任务的发起顺序。`FakeLLM` 提供了 `calls` 和 `calls_with_messages` 两个记录列表供测试断言使用（例如 `calls_with_messages[1][1]` 代表第 2 次调用时传入的消息列表）。
- **由 `sorted` 锁定的发起顺序**：引擎内部通过 `sorted` 排序保证了稳定的并发发起顺序——需要重新思考的角色按姓名排序、多场景按地点 ID 排序。同一场景内所有就绪的角色会进入同一节拍：没有存续意图、意图已到期或被事件点名的角色会发起思考调用，其余角色则直接沿用存续意图（`standing`）；每拍生成的 `narrative` 事件会点名在场全体角色，使他们在下一拍全部重新思考。

## 常见排序陷阱（编写测试时最容易踩坑的地方）

- **中文姓名按 Unicode 码点排序**：`丙`（U+4E19）< `乙`（U+4E59）< `甲`（U+7532）。因此同一拍里有多个角色需要重新思考时，会按照「丙 → 乙 → 甲」的顺序消费 `DeliberationOutput` 队列。建议在 `enqueue` 入队代码的行尾加上注释标明对应的角色（例如 `# 乙跳戏`、`# 甲正常`）。

## 单拍入队顺序指南

1. 按就绪角色预置 `DeliberationOutput`。玩家注入或沿用旧计划时跳过。主线终局要填 `new_mainline`，尚未拆解的主线要在 `new_subgoals` 中填写带 `text` 和 `check` 的步骤，缺答会定向重试一次。
2. 每个有宣言的场景预置一份 `SceneDecision`，显式填写 `lines`、`changes` 和 `time_passed_minutes`。准入失败的场景只预置一次修订。再次失败时检查状态与日志均未改变。
3. 全部场景通过后，按地点 ID 顺序预置 `SimulateOutput`。正文断言读取 `prose`，世界事实断言读取 `result` 和 `effects`。纯定时器节拍无需场景响应。
4. 记忆按冻结听众自动生成。超过上限才预置 `CondenseOutput`。按导演周期预置 `DirectorOutput`，目标完成需预置符合条件的实际变更或可见发言。单场景可使用 `test_engine.py` 的 `BeatScript`。

## 编写测试的规范约定

- 所有测试函数均写成同步函数，内部通过 `anyio.run(fn, *args)` 运行异步代码；若需传递关键字参数，请使用 `functools.partial` 包装（因为 `anyio.run` 不直接接收 kwargs）；项目中不使用 `pytest-asyncio`。
- 断言警告日志时，务必在调用 `anyio.run` **之前**设置 `caplog.set_level(logging.WARNING, logger="world_engine")`，随后通过 `any("关键片段" in r.message ...)` 检查日志内容。
- 日志角色前缀约定：四个主要角色的日志分别带有 `[思考者]`、`[叙事者]`、`[裁决者]`、`[导演]` 前缀，确定性机制与准入校验日志带有 `[引擎]` 前缀；编写日志断言时应匹配前缀之后的稳定业务信息。
- `conftest.py` 仅提供两个基础 fixture：`world_config`（包含甲、乙两名角色在 `room`，另有 `hall` 地点与 `茶杯` 物品）和 `fake_llm`。需要构造特殊世界配置时，请使用 `world_config.model_copy(update=…)` 派生。
- `test_state.py` 直接构造 `WorldState` 实例来测试状态机逻辑（完全不涉及 `FakeLLM`），使用 `isinstance(outcome, Applied / Rejected)` 断言变更结果，并通过 `WorldState.model_validate_json(state.model_dump_json())` 验证序列化往返。
- 测试文件的 Ruff 豁免规则（`S101` / `PLR2004` / `SLF001` / `D103`）已在 `pyproject.toml` 中配置；但测试文件中的辅助函数（如 `_action`、`_enqueue_beat`）仍需编写规范的 docstring。

