# `tests/` 测试套件导览

本目录为完全离线的确定性单元测试套件；全局编码规范请参阅项目根目录下的 `AGENTS.md`。

## 确定性测试机制（`fakes.py` 中的 `FakeLLM`）

- **按 Schema 类型分桶的先进先出（FIFO）队列**：调用 `enqueue(DeliberationOutput(...))` 预置的响应，只会被 `complete(..., DeliberationOutput)` 消费；如果对应的桶为空，会直接抛出 `LLMFormatError`（测试中不预置响应即代表故意模拟调用失败）；`DirectorOutput` 例外：桶为空时返回空裁决，可通过 `FakeLLM(default_director=False)` 关闭；若入队类型不匹配则会抛出 `TypeError`。
- **无内部挂起的原子调用**：`complete` 虽然是 `async` 方法，但**内部没有任何 `await` 挂起点**，因此每次调用都会原子化完成，队列的消费顺序严格等于任务的发起顺序。`FakeLLM` 提供了 `calls` 和 `calls_with_messages` 两个记录列表供测试断言使用（例如 `calls_with_messages[1][1]` 代表第 2 次调用时传入的消息列表）。
- **由 `sorted` 锁定的发起顺序**：引擎内部通过 `sorted` 排序保证了稳定的并发发起顺序——需要重新思考的角色按姓名排序、多场景按地点 ID 排序。同一场景内所有就绪的角色会进入同一节拍：没有存续意图、意图已到期或被事件点名的角色会发起思考调用，其余角色则直接沿用存续意图（`standing`）；每拍生成的 `narrative` 事件会点名在场全体角色，使他们在下一拍全部重新思考。

## 常见排序陷阱（编写测试时最容易踩坑的地方）

- **中文姓名按 Unicode 码点排序**：`丙`（U+4E19）< `乙`（U+4E59）< `甲`（U+7532）。因此同一拍里有多个角色需要重新思考时，会按照「丙 → 乙 → 甲」的顺序消费 `DeliberationOutput` 队列。建议在 `enqueue` 入队代码的行尾加上注释标明对应的角色（例如 `# 乙跳戏`、`# 甲正常`）。
- **记忆生成批次的顺序 ≠ 角色思考的顺序**：每个节拍只会发起一次 `MemoryBatchOutput` 批量调用，其中的 `entries` 涵盖所有感知到事件的角色，但落账顺序遵循角色在配置字典中的声明顺序（通常是甲先乙后）；而 `DeliberationOutput` 则是按姓名码点顺序消费（乙先甲后）——在同一个测试用例里这两套顺序是并存的，切勿混淆。

## 单拍入队顺序指南

- **单场景一拍的标准入队顺序（`BeatScript` / `_enqueue_beat`）**：
  1. 重新思考的角色人数 × `DeliberationOutput`（玩家注入意图的角色消耗 0 次；触发跳戏重试、意图复读重试或目标漏填重试的角色会各自多消耗 1 次；`speech` 字段默认为 `None`，不影响分桶）；
  2. **1 次** `SimulateOutput`（叙事合成）；
  3. 1 次 `ReviewVerdict` ∥ 1 次 `ExtractOutput`（审校与提取在同一个 task group 中并行发起，按桶消费顺序是审校先于提取）；
  4. *[仅当触发审校否决重写时]*：额外消耗 1 次 `SimulateOutput`（重写）→ 1 次 `ReviewVerdict`（复审）→ 1 次 `ExtractOutput`（重新提取）。注意 `_enqueue_beat` 辅助函数默认只预置通过（`clean=True`）的审校结果，测试审校重写回路时需要手动入队；任一次审校调用失败或复审仍不合规都会终止本局；
  5. 1 次 `MemoryBatchOutput`（批量记忆生成）→ 需要压缩记忆的角色人数 × `Condense`；
  6. *[当 `beat % every == 0` 时]*：1 次 `DirectorOutput`（导演评估）。
  拍后维护的「记忆生成」与「导演评估」两路并行发起，由于 `FakeLLM` 是按输出类型分桶的，**不同类型之间的消费先后顺序并不影响测试确定性**，而同一类型桶内的消费顺序依然由 `sorted` 严格锁定。
- **意图复读拦截（由引擎校验层强制执行，提示词仅做引导）**：如果角色重新思考后给出的新行动意图与上一拍的 `standing.text` 一字不差（玩家手动注入的意图除外），引擎会触发一次定向重试（多消耗 1 次 `DeliberationOutput`，并在重试提示词中指明「上一拍意图与存续打算逐字相同」及原稿内容），重试后的结果无论是否仍重复都会直接采用（最多只重试一次，并记录 `[引擎] 意图复读，纠偏重想` 警告日志）；若重试调用失败，则按思考生成失败处理。因此在编写多拍连续运行的测试时，每一拍预置的意图文本应当有所区分，否则会意外触发复读重试而多消耗队列中的响应。
- **目标立法必填校验（由引擎校验层强制执行，提示词仅做引导）**：当角色的主线处于终局状态（`completed` / `failed` / `suspended`）时，本次 `DeliberationOutput` 必须填写 `new_mainline`；当目标树没有任何子目标且主线处于 `active` 状态时，本次输出必须填写 `new_subgoals`。测试辅助函数 `_deliberation` 默认自带了一组预设子目标（`_CANNED_SUBGOALS`，对于已经有子目标的角色不会产生副作用，因为引擎只在满足必填条件时才会将其铸造为状态变更）。如果漏填，引擎会触发一次定向重试（多消耗 1 次 `DeliberationOutput` 并附上必填提醒），若重试后依然漏填，则抛 `EngineAbortedError` 终止本局。校验通过后，引擎会生成 `SetMainline` 或 `AddSubGoal`（节点 ID 依次为 `台阶1`…`台阶N`）暂存起来，等本拍状态提取变更执行完毕后，再送入 `apply_change` 准入关卡结算（提取变更在先，目标立法殿后）；若节点 ID 发生冲突被准入关卡拒绝，则会记录警告并跳过。
- **导演意图纠偏（全局唯一判定权）**：`DirectorOutput` 可包含 `corrections` 列表（含角色 `name` 与 `directive` 指令，空列表代表全员行动均贴合目标）。纠偏指令会写入 `CharacterState.directive`，等到**下一拍**该角色重新思考时注入思考提示词的「### 纠偏（导演指令）」小节，并在发起调用前立即清空（无论本次思考生成成功与否）；对于玩家手动注入意图的角色（`standing.from_player`），导演不作评判也不覆盖；若纠偏指令中的角色名不在册，则仅记录警告日志。相关专项测试见 `test_engine.py` 中的导演纠偏测试。
- **审校失败与内容否决**：`ReviewVerdict` 桶为空代表审校调用失败，直接抛 `EngineAbortedError` 终止本局；审校官返回 `clean=False` 时进入「重写 → 复审 → 重新提取」回路，重写调用失败、复审调用失败或复审仍不合规同样终止本局。`clean=False` 时必须附带非空 `violations`（Schema 强制校验）。
- **提取耗时上限截断**：当 `ExtractOutput.time_passed_minutes` 超过 120 分钟时，会被强制截断为 120 分钟并记录警告日志；测试时可以在 `ExtractOutput` 中传入超大数值，断言时钟实际只推进了 120 分钟。
- **空场定时节拍（无角色就绪，仅有定时器到点）**：此时无需预置任何 `DeliberationOutput` 或 `SimulateOutput`——因为没有角色发表宣言，也不会发起叙事调用，到点的定时器会正常出队生成 `environment` 事件，随后正常执行拍后维护（感知到该事件的角色仍需预置 `MemoryBatchOutput`）。
- **等待中的角色不消耗思考调用**：带有 `wait` 条件的宣言在消耗 1 次 `DeliberationOutput` 后即进入挂起状态，等待期间不会进入宣言列表，因此零调用；若场上所有角色都在等待且本拍没有任何事件发生，引擎会提前返回（回合数 `step` 不增加），直到等待到期或被匹配的事件唤醒后才恢复入队。注意带 `wait` 的宣言同样受目标立法必填规则约束（预设子目标同样生效）。
- **多场景并行测试**：多场景测试不使用单场景的 `BeatScript`，而是手动按序入队——每个有角色活动的场景各需预置一组 `SimulateOutput` + `ReviewVerdict` + `ExtractOutput`（按地点 ID 字母序发起，例如 `hall` 先于 `room`）；故意少预置某一组 `SimulateOutput` 即可模拟该场景叙事生成失败（整局随之中止）。即便有多个场景，全节拍的记忆生成依然只发起一次 `MemoryBatchOutput` 批量调用。
- **场景描述改写与事件落点**：场景环境描述的更新由提取官通过 `SetAttribute(地点ID, "description", …)` 走准入关卡完成；每拍生成的 `narrative` 叙事事件固定记录在当前场景地点名下，即使提取出了 `MoveSubject` 将角色移往别处，本拍叙事事件依然留在原地点。

## 编写测试的规范约定

- 所有测试函数均写成同步函数，内部通过 `anyio.run(fn, *args)` 运行异步代码；若需传递关键字参数，请使用 `functools.partial` 包装（因为 `anyio.run` 不直接接收 kwargs）；项目中不使用 `pytest-asyncio`。
- 断言警告日志时，务必在调用 `anyio.run` **之前**设置 `caplog.set_level(logging.WARNING, logger="world_engine")`，随后通过 `any("关键片段" in r.message ...)` 检查日志内容。
- 日志角色前缀约定：五个大模型角色的日志分别带有 `[思考者]`、`[叙事者]`、`[审校官]`、`[提取官]`、`[导演]` 前缀，确定性机制与准入校验日志带有 `[引擎]` 前缀；编写日志断言时应匹配前缀之后的稳定业务信息。
- `conftest.py` 仅提供两个基础 fixture：`world_config`（包含甲、乙两名角色在 `room`，另有 `hall` 地点与 `茶杯` 物品）和 `fake_llm`。需要构造特殊世界配置时，请使用 `world_config.model_copy(update=…)` 派生——注意 `update` 中角色列表的声明顺序就是批量生成记忆时的角色顺序。
- `test_state.py` 直接构造 `WorldState` 实例来测试状态机逻辑（完全不涉及 `FakeLLM`），使用 `isinstance(outcome, Applied / Rejected)` 断言变更结果，并通过 `WorldState.model_validate_json(state.model_dump_json())` 验证序列化往返。
- 测试文件的 Ruff 豁免规则（`S101` / `PLR2004` / `SLF001` / `D103`）已在 `pyproject.toml` 中配置；但测试文件中的辅助函数（如 `_action`、`_enqueue_beat`）仍需编写规范的 docstring。

