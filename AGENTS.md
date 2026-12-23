# Repository Guidelines

## 项目结构

引擎源码位于 `src/world_engine/`。`cli.py` 提供命令行入口，`engine.py` 按角色的 `next_free` 调度场景，`simulation/` 编排叙事、审校和提取。角色提示词存放在 `corpus/roles/`。

每个剧本使用一个 `configs/<配置名>.json` 文件。所有字段必填，空值按类型显式写为 `null`、`[]` 或 `{}`。修改源码或测试前，先阅读对应目录的 `src/world_engine/AGENTS.md` 或 `tests/AGENTS.md`。

## 开发与运行

使用 Python 3.14 和 uv，在仓库根目录执行以下命令。

- `uv sync` 安装项目和开发依赖。
- `uv build` 构建源码包和 wheel。
- `uv run world-engine run --config configs/cafe.json --steps 4` 运行四步模拟。

模拟会调用模型服务。参照 `.env.example` 在本地 `.env` 中配置 `OPENAI_API_KEY`。请勿提交密钥或运行时存档。

## 编码规范与状态管理

使用四空格缩进、绝对导入和 100 字符行宽。模块与函数采用 `snake_case`，类采用 `PascalCase`。文档、注释和提示词使用中文，句末加句号。

模型调用集中在 `llm.py`，输出须通过 Pydantic 校验。修改输出格式时同步更新提示词和 Schema。世界状态变更统一经过 `state.apply_change`，拒绝变更时不得留下副作用。事件日志只允许追加。

## 离线测试与提交前检查

在 `tests/test_<模块名>.py` 中编写 `test_<行为>` 同步测试函数。用 `anyio.run` 驱动异步代码，通过 `tests/fakes.py` 的 `FakeLLM` 预置响应。测试禁止访问真实模型服务。

修改状态规则时，同时覆盖准入成功和拒绝后状态不变的情形。可先运行 `uv run pytest tests/test_state.py`，提交前执行完整检查。

```bash
uv run ruff format src tests
uv run ruff check src tests
uv run basedpyright
uv run pytest
```

## 提交与合并请求

近期提交使用简短的中文摘要，可按改动类型添加前缀，例如 `docs: 在 README 顶部添加 shields.io 徽章`。

合并请求建议说明改动目的、受影响的行为和验证结果。有相关议题时附上链接。若修改剧本或存档格式，请说明兼容性，并提供可复现的命令。
