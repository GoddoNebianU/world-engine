# 项目知识库（AGENTS.md）

**生成日期：** 2026-12-02
**当前分支：** main

## 架构概览

多智能体世界模拟与角色扮演引擎：**多场景并行离散事件调度 + 角色目标树 + 状态变更唯一准入 + 单文件 JSON 剧本 + git 版本化存档**。
技术栈：Python 3.14 · uv · Pydantic v2 · LangChain（OpenAI 兼容接口）· AnyIO · Typer。

核心约束：

- 世界状态完全结构化；
- 事件流只追加，不修改；
- 大模型输出全部经过 Pydantic Schema 校验；
- 所有状态变更通过 `state.apply_change` 唯一准入关卡；
- 任一运行阶段失败立即终止，并保存当前状态与失败记录。

五个大模型角色：

- **思考者**：角色自己决定下一步做什么；
- **叙事者**：把当前场景的互动写成正文；
- **审校官**：检查叙事是否违反世界边界与在场约束；
- **提取官**：把正文还原为结构化状态变更；
- **导演**：判定目标进度与场面张力，下发行动纠偏。

其余环节由确定性代码执行：时间调度、时钟推进、定时事件、等待唤醒、目标里程碑、死胡同主线挂起、场景描述更新。角色名册与世界地图对大模型封闭：新增角色、开辟地点只能通过玩家指令或引擎 API。

## 目录结构

```
./
├── src/world_engine/     # 引擎核心（模块分层见 src/world_engine/AGENTS.md）
├── tests/                # pytest 离线测试（规范见 tests/AGENTS.md）
├── configs/              # 单文件 JSON 剧本，文件名即配置名
├── saves/                # 运行时存档，每个存档是独立 git 仓库
└── .env                  # 模型服务密钥与端点
```

每个剧本是 `configs/<配置名>.json` 一个文件，所有内容内联在同一个文件中：

- 顶层：`start_clock`、`max_steps`、`worldview`、`storyteller`、`relations`、`memory`、`director`、`dynamics`、`story`、`locations`、`characters`、`items`；
- `worldview.statement` 是恒定背景；
- `storyteller` 包含 `name`、`tendency`；
- `locations` 条目直接包含 `id`、`name`、`description`、`attributes`、`room`、`neighbors`；
- `characters` 条目直接包含 `name`、`persona`、`speech_style`、`traits`、`memories`、`location`、`goal`、`retirable`、`goal_invincible`；
- `items` 条目直接包含 `name`、`location`、`holder`、`attributes`。

配置层规则：

- 所有字段必填，无默认值、无可省略项；
- 空值必须显式写 `null`、`[]` 或 `{}`；
- 未知字段触发 `ConfigError`；
- 同一个物理房间不得拆成多个地点：`locations[*].room` 重复会报错；
- `retirable: false` 锁定角色，玩家指令与引擎 API 都无法退场；
- `goal_invincible: true` 锁定角色目标：节点不得进入 `failed` / `suspended`，进行中的主线不可被 `set_mainline` 替换，主线完结后才允许开启新主线。

讲述者 `tendency` 注入思考、叙事与导演提示词，约束目标取舍、场面推进、目标判定和意图纠偏。角色自身的 `speech_style` 只影响该角色的台词。

## 核心功能索引

| 功能模块 | 所在代码位置 |
|---|---|
| 节拍主循环 / 多场景并行 / 策略过滤 / 动态增删 API | `engine.py`：`Engine.advance`、`_run_beat`、`_deliberate`、`_maintain`、`add_*/retire_*/remove_item` |
| 叙事模拟管线 | `simulation/`：`intentions.py` 汇总意图、`narrator.py` 合成叙事、`reviewer.py` 审校、`extractor.py` 提取状态变更、`pipeline.py` 编排 |
| 状态变更唯一准入（12 种类型） | `state.py`：`apply_change`；地点描述更新同样走 `set_attribute` |
| 目标树 | `schemas.py`：`GoalTree` / `MainGoal` / `SubGoal` |
| 事件流与感知过滤 | `events.py`：`EventLog`、`event_visible_to`、`render_events` |
| 定时器 / 触发器 / 等待唤醒 | `scheduling.py`：`fire_due_timers`、`fire_world_triggers`、`wake_due_waiters`、`wake_matching_waiters`、`next_boundary` |
| 大模型调用 / 重试 / 拒答识别 / 低推理档位 | `llm.py`：`DeepSeekClient.complete`、`_rejection`、`register_low_effort` |
| 共享提示词组装 | `prompts.py`；角色系统提示词在 `corpus/roles/` |
| 导演评估 | `director.py`：`apply_director_verdict`、`pending_resolutions`、`enforce_exhausted_mains`；由 `upkeep.run_director` 调用 |
| 拍后维护 | `upkeep.py`：`update_memories`、`run_director` |
| 存档读写 / git 提交 / 失败记录 | `store.py`：`RunStore.persist_state`、`load_state`、`commit`、`write_failure` |
| 剧本加载 | `config.py`：`load_config` 读取并校验单个 JSON 文件 |
| 命令行入口 | `cli.py`：`run` / `resume` / `--forever` / `Ctrl-C` / 交互指令 |

## 关键符号速查

| 符号名称 | 类型 | 所在文件 | 主要调用方 | 职责说明 |
|---|---|---|---|---|
| `Engine` | class | `engine.py` | `cli` | 节拍推进主循环；异常时保存状态并终止 |
| `EngineAbortedError` | exception | `errors.py` | `engine` / `simulation` / `upkeep` / `cli` | 任一阶段失败时抛出，带 `stage` 与 `detail` |
| `apply_change` | method | `state.py` | `engine` / `director` | 状态变更唯一准入关卡，返回 `Applied \| Rejected` |
| `_run_beat → pipeline.run → _apply_changes → apply_change` | 调用链 | `engine.py` | 主结算链路 | 合成叙事、提取变更、准入落账、推进 `next_free` |
| `fire_due_timers` / `fire_world_triggers` / `wake_due_waiters` / `wake_matching_waiters` / `next_boundary` | fn | `scheduling.py` | `engine.advance` | 确定性调度 |
| `legislative_mandate` / `settle_declaration` / `stash_legislation` | fn | `legislation.py` | `engine` | 目标拆解校验与宣言结算 |
| `StorytellerCard` | class | `schemas.py` | `config` / `state` / `store` / `prompts` | 讲述者模型；`tendency` 注入思考、叙事、导演提示词 |
| `GoalTree.ready` / `blocked` | methods | `schemas.py` | `prompts` | 计算可推进与受阻子目标 |
| `EventLog` / `event_visible_to` | class / fn | `events.py` | `engine` / `upkeep` | 只追加事件日志与感知过滤 |
| `RunStore.persist_state` / `load_state` / `commit` | methods | `store.py` | `engine` | 读写存档、提交 git、记录失败 |
| `changes_menu` | fn | `prompts.py` | `extractor` | 生成提取官可用的状态变更菜单 |
| `apply_director_verdict` | fn | `director.py` | `upkeep` | 更新目标节点、生成里程碑、写入纠偏指令 |
| `_is_meta_thought` | fn | `engine.py` | 想法纠偏 | 检测角色想法中的出戏词 |
| `load_config` | fn | `config.py` | `cli` | 校验单个 JSON 剧本并生成 `WorldConfig` |
| `main` | fn | `cli.py` | `world-engine` | Typer 主入口 |

## 编码规范与项目约定

- 文档、注释、提示词使用中文，句子以句号结尾；Ruff 已配置 `RUF001-003`、`D400`、`D415` 豁免。
- Ruff `select=["ALL"]`，行宽 100，目标 `py314`；豁免项与原因记录在 `pyproject.toml`。
- Basedpyright `typeCheckingMode="all"`；唯一豁免是 `reportCallInDefaultInitializer`（Typer 惯例）。
- `src/` 布局，模块名小写加下划线，统一绝对导入。
- 数据模型和模型输出 Schema 使用 `frozen=True, extra="forbid"`；`DirectorOutput` 例外，使用 `extra="ignore"`。可变状态类标 `# allow: MUTABLE_OK`。
- 单元测试为同步函数，内部用 `anyio.run` 驱动异步逻辑，不使用 `pytest-asyncio`。
- 自定义异常使用 `@dataclass(frozen=True, slots=True)`，包括 `ConfigError`、`StoreError`、`LLMFormatError`、`EngineAbortedError`。
- Python 版本由 `requires-python`、`.python-version`、`uv.lock` 锁定在 `>=3.14`。
- 配置层不设默认值：`WorldConfig`、`MemorySettings`、`DirectorSettings`、`DynamicsSettings`、`LocationSpec`、`ItemSpec` 的字段全部必填。

## 严禁事项（Anti-Patterns）

- **严禁在 `llm.py` 之外直接调用大模型**：下游只接收校验通过的 Pydantic 实例。
- **严禁绕过 `state.apply_change` 修改世界状态**：被拒绝的变更不得留下副作用。
- **严禁修改或删除已写入的事件**：`events.jsonl` 是唯一事实来源。
- **记忆只能追加，超限时压缩为摘要**：输入事件必须经过 `event_visible_to` 过滤。
- **存档采用原子写入**：先写临时文件再重命名；事件流只追加。
- **严禁静默跳过失败阶段**：思考、叙事、审校、提取、记忆、导演任一失败都抛 `EngineAbortedError`，保存状态与 `failure.json` 后终止。
- **时间调度严格基于 `next_free`**：不得退回固定步长全局 tick；同一场景就绪角色同拍宣言；耗时统一推进全体宣言者时钟。
- **叙事与提取提示词只包含当前场景信息**：容量与策略限制在 `apply_change` 和 `engine` 策略过滤器中执行。
- **一房一场景**：同一 `room` 不得出现在多个地点；加载时校验。
- **测试必须离线**：通过 `FakeLLM` 队列预置返回值，不得请求真实 API。
- **代码、注释、文档只描述当前逻辑**：不得记录历史变更对比。

## 特色机制

- **变更结果联合类型**：`apply_change` 返回 `Applied | Rejected`，调用方用 `isinstance` 分支。
- **目标树写时复制**：`GoalTree`、`SubGoal` 不可变，更新用 `model_copy(update=…)`；完结主线归档到 `goal_history`。
- **存档是 git 仓库**：首次创建或打开旧存档时 `git init`；每次落盘 `git add -A` + `git commit`；提交信息包含步数与世界时间；`run.log`、`*.tmp` 被忽略。
- **失败记录**：异常时写 `failure.json`（类型、阶段、消息、堆栈、步数、世界时间、记录时间），并把当前状态与事件流一起提交；下次成功落盘删除该文件，历史保留在 git。
- **主线更替与兜底**：角色通过 `set_mainline` 立新主线；`close_on_subgoals: true` 时子目标全部达成自动结案；失败或挂起子目标不会误判为达成；死胡同主线进入导演待收口清单，连续多个周期未解决时自动挂起。
- **目标强保护**：`CharacterState.goal_invincible` 为真时，`apply_change` 拒绝任何 `failed` / `suspended` 目标状态与进行中主线的替换；系统自动挂起与导演强制收口都会跳过该角色。
- **封闭名册与地图**：提取官不能增删角色或地点；新角色与地点只能通过玩家指令或引擎 API；`retirable` 随角色状态存入 `characters/<名>.json`。
- **导演纠偏**：每拍对照当前意图与目标树，偏离时写入 `CharacterState.directive`，下一次思考时注入并清空；玩家注入的意图不参与评判。
- **讲述者约束**：`tendency` 注入思考、叙事、导演提示词；目标取舍、场面推进、目标判定与纠偏必须符合该倾向。
- **日志署名**：模型角色日志带 `[思考者]`、`[叙事者]`、`[审校官]`、`[提取官]`、`[导演]`；确定性逻辑带 `[引擎]`。

## 常用命令

```bash
uv sync
uv run pytest                      # 314 项离线测试
uv run ruff check src tests
uv run ruff format src tests
uv run basedpyright
uv run world-engine run --config configs/cafe.json --steps 4
uv run world-engine run --config configs/cafe.json --forever
uv run world-engine resume <存档名> --steps 4
```

## 补充说明

- 未配置远端 CI 或 pre-commit；提交前手动运行 `pytest`、`ruff`、`basedpyright`。
- 模型服务：`OPENAI_API_KEY` 提供密钥；`OPENAI_BASE_URL`、`WORLD_ENGINE_MODEL`、`WORLD_ENGINE_LIGHT_MODEL`、`WORLD_ENGINE_REASONING_EFFORT` 可用环境变量或 `run` / `resume` 的 CLI 参数覆盖，CLI 优先。
- `Ctrl-C` 由 `cli.py` 注册的 `SIGINT` 处理器接管，在节拍边界结束；未完成节拍丢弃，已完成节拍已落盘。
- 交互指令：`+角色:名:人设:主线:地点`、`+地点:id:名:描述`、`-角色:名`、`-地点:id`、`-物品:名`。
- 测试覆盖：重试与拒答（`test_llm`）、提示词（`test_prompts`）、12 种状态变更（`test_state`）、存档往返与 git/failure（`test_store`）、跨场景隔离 / 同拍宣言 / 失败终止 / 目标结算 / 策略过滤 / 导演纠偏（`test_engine`）、模拟管线（`test_simulator`）、单 JSON 剧本校验（`test_config`）、CLI 冒烟（`test_cli`）。
- `src/world_engine/py.typed` 提供 PEP 561 类型标记。
- 存档加载器只识别目录式存档；提示词中的行为约束与 Pydantic Schema 必须同步修改。
