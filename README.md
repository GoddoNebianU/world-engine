# world-engine

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pydantic](https://img.shields.io/badge/Pydantic-2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)

多智能体世界模拟与角色扮演引擎。世界状态完全结构化，事件流只追加，大模型输出全部经过 Pydantic Schema 校验。

## 简介

`world-engine` 把一场持续演进的群像故事拆成五个大模型角色，再由一套确定性代码负责时间、调度与落账：

- **思考者**：站在角色自己的立场上决定下一步做什么。
- **叙事者**：把当前场景里的行动与对话写成正文。
- **审校官**：检查叙事是否越过世界边界与在场约束。
- **提取官**：把正文还原为结构化的状态变更。
- **导演**：判定目标进度与场面张力，必要时下发行动纠偏。

时间推进、定时事件、等待唤醒、目标里程碑、场景描述更新等环节全部由确定性代码执行。角色名册与世界地图对大模型封闭：新增角色、开辟地点只能通过玩家指令或引擎 API。

## 核心特性

- **结构化世界状态**：角色、地点、物品、目标树、定时器与触发器全部是可校验的数据模型。
- **事件溯源**：`events.jsonl` 只追加、不修改，是存档的唯一事实来源。
- **唯一准入关卡**：所有状态变更都经过 `state.apply_change`，被拒绝的变更不会留下副作用。
- **多场景并行**：同一节拍内不同场景的叙事合成并行执行，同一场景就绪角色同拍宣言。
- **目标树**：每个角色拥有一棵可拆解、可依赖、可结案的主线与子目标树。
- **失败即终止**：任一模型阶段失败都会保存当前状态与 `failure.json` 后结束本局，不静默跳过。
- **git 版本化存档**：每次落盘自动提交，存档历史可回溯、可手动编辑后恢复。
- **单文件剧本**：一个 JSON 文件就是一套完整世界，字段显式、零隐式默认值。

## 快速开始

### 环境要求

- Python `>= 3.14`
- [uv](https://docs.astral.sh/uv/)
- git

### 安装

```bash
uv sync
```

### 配置模型服务

本项目通过标准的 OpenAI 兼容接口调用模型。API Key 从环境变量读取；接口地址、主模型、轻量模型与推理档位可通过环境变量或 CLI 参数指定：

| 配置项 | 环境变量 | CLI 参数 | 默认值 |
| :--- | :--- | :--- | :--- |
| API Key | `OPENAI_API_KEY` | 仅环境变量 | 必填 |
| 接口地址 | `OPENAI_BASE_URL` | `--base-url` | `https://api.openai.com/v1` |
| 主模型 | `WORLD_ENGINE_MODEL` | `--model` | `gpt-4o-mini` |
| 轻量模型 | `WORLD_ENGINE_LIGHT_MODEL` | `--light-model` | 沿用主模型 |
| 推理档位 | `WORLD_ENGINE_REASONING_EFFORT` | `--reasoning-effort` | 不发送 |

OpenAI 示例：

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1
export WORLD_ENGINE_MODEL=gpt-4o-mini

uv run world-engine run --config configs/cafe.json --steps 4
```

DeepSeek 示例：

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.deepseek.com/v1
export WORLD_ENGINE_MODEL=deepseek-chat
export WORLD_ENGINE_LIGHT_MODEL=deepseek-chat
export WORLD_ENGINE_REASONING_EFFORT=medium

uv run world-engine run --config configs/cafe.json --steps 4
```

也可以直接用 CLI 覆盖：

```bash
uv run world-engine run --config configs/cafe.json --steps 4 \
  --base-url https://openrouter.ai/api/v1 \
  --model openai/gpt-4o-mini \
  --light-model openai/gpt-4o-mini
```

`run` 与 `resume` 都支持这些参数，CLI 参数优先于环境变量。密钥也可以写入项目根目录的 `.env`（已被 `.gitignore` 忽略），参考 `.env.example`。

### 运行

```bash
# 连续运行 4 个回合
uv run world-engine run --config configs/cafe.json --steps 4

# 持续运行，直到手动中断
uv run world-engine run --config configs/cafe.json --forever

# 每回合结束后接受玩家指令
uv run world-engine run --config configs/cafe.json --interactive

# 从已有存档继续
uv run world-engine resume <存档名> --steps 4
```

`--config` 接收单个 JSON 剧本文件，支持绝对或相对路径。按 `Ctrl-C` 会在节拍边界结束：已完成的节拍已经落盘，正在执行的节拍丢弃，之后用 `resume` 继续。

交互模式下可用指令：

```text
+角色:名:人设:主线:地点
+地点:id:名:描述
-角色:名
-地点:id
-物品:名
角色名: 想做的事
```

## 一个回合的执行顺序

1. **时间调度**：把时钟推进到角色 `next_free` 与定时器触发时刻中最早的时间点，唤醒到点角色。同一场景内就绪角色同拍宣言，按姓名排序；玩家注入的意图优先替换。
2. **定时事件**：到点的定时器先生成 `environment` 事件；`propagation: loud` 的事件可传到 `neighbors` 声明的邻接地点。
3. **等待**：带 `wait` 的宣言进入挂起状态，不发起新宣言、不消耗时间；等待期限到期或匹配事件出现后唤醒。
4. **想法与意图**：需要重新思考的角色并行调用模型，生成 `thoughts` 与 `intention`，可附带 `speech`。出戏、复读上一拍意图或缺少目标拆解时各重试一次；重试后仍不满足要求则终止本局。
5. **意图收集**：按场景汇总宣言、定时事件与触发器，不调用模型。
6. **叙事合成**：每个场景一次模型调用，场景之间并行。叙事者只能看到当前场景的环境、在场角色、人物关系和近期事件。
7. **合规审校**：审校官检查未在场人物出场、跨场景移动、未注册地点。发现违规时携带违规清单重写一次并复审；复审仍不合规则终止本局。
8. **状态提取**：提取官对照当前状态快照，提取 `time_passed_minutes` 与状态变更；场景描述变化通过 `set_attribute` 提交。
9. **统一落账**：所有变更逐条经过 `state.apply_change`。未知对象、悬空引用、容量上限或策略限制会被拒绝且不产生副作用。随后推进所有宣言角色的 `next_free`，追加一条 `narrative` 事件。
10. **拍后维护**：记忆生成与导演评估并行执行。记忆批次为所有感知到本拍事件的角色追加记忆，超过 `cap` 时压缩为摘要。导演判定目标节点、评估张力、处理待收口主线并下发纠偏指令。任一路失败都会终止本局。

## 剧本配置

每个剧本是 `configs/` 下的一个 JSON 文件，文件名即配置名，例如 `configs/cafe.json`。所有字段必须出现；允许显式 `null`、`[]`、`{}`，但禁止省略字段，禁止在加载器中补默认值。未知字段会被拒绝。

### 完整示例

```json
{
  "start_clock": "14:30",
  "max_steps": 16,
  "worldview": {
    "statement": "跨作品同人舞台：下午两点半的街角咖啡馆。昨天下午有人在这家店里落下一份没写完的手稿。"
  },
  "storyteller": {
    "name": "冷面史官",
    "tendency": "克制、少反转，冲突由人物利益自然产生。"
  },
  "relations": {
    "福尔摩斯": "与甄嬛互相试探，彼此都清楚对方在隐瞒。"
  },
  "memory": {
    "cap": 40,
    "condense_keep": 8
  },
  "director": {
    "every": 1,
    "act_above": 70
  },
  "dynamics": {
    "max_characters": 12,
    "max_locations": 8,
    "max_items": 40,
    "item_lifecycle": true
  },
  "story": {
    "arc": "一份少了关键一页的手稿，把四个各怀心事的人聚在了同一间咖啡馆里。",
    "timers": [],
    "triggers": [],
    "casting": {}
  },
  "locations": [
    {
      "id": "cafe_main",
      "name": "咖啡馆大厅",
      "description": "午后两点半的城市咖啡馆，靠窗座位与吧台同处一室。",
      "attributes": {},
      "room": "城市咖啡馆",
      "neighbors": []
    }
  ],
  "characters": [
    {
      "name": "福尔摩斯",
      "persona": "观察力敏锐，说话直接。",
      "speech_style": "短句，先给结论再给依据。",
      "traits": {
        "职业": "侦探"
      },
      "memories": [],
      "location": "cafe_main",
      "goal": {
        "main": {
          "text": "离店前查明昨天丢在这家店里的手稿如今在谁手里",
          "close_on_subgoals": true
        }
      },
      "retirable": true,
      "goal_invincible": false
    }
  ],
  "items": [
    {
      "name": "缺页的手稿",
      "location": "cafe_main",
      "holder": "福尔摩斯",
      "attributes": {
        "状态": "对折过两次，明显少了一页"
      }
    }
  ]
}
```

### 字段说明

- `start_clock`：`HH:MM` 字符串，必须加引号。
- `max_steps`：未在命令行指定 `--steps` 时的默认最大回合数。
- `worldview.statement`：恒定背景设定，注入所有提示词。
- `storyteller`：讲述者。`tendency` 注入思考、叙事与导演提示词，约束目标取舍、场面推进、目标判定和纠偏。
- `relations`：角色名到一句话关系描述，注入叙事提示词。
- `memory`：`cap` 为角色记忆条数上限，`condense_keep` 为压缩时保留的最近条数。
- `director`：`every` 为每隔几拍调用一次导演；`act_above` 为张力阈值。
- `dynamics`：角色、地点、物品的数量上限，`null` 表示不限；`item_lifecycle` 控制提取官能否增删物品。
- `story`：`arc` 是只给导演看的剧情脊柱；`timers` 是到点触发的环境事件；`triggers` 是按事件条件触发的一次性事件；`casting` 是角色走向提示。`timers` 与 `triggers` 的 `id` 共享命名空间。
- `locations`：`id` 唯一；`room` 用于阻止同一物理房间拆成多个地点，重复会报错；`neighbors` 是单向听觉邻接；`attributes` 中的 `留场原因` 会注入叙事，说明角色暂时不能离开的现实原因。
- `characters`：`speech_style` 可为 `null`；`memories` 是初始长期记忆；`traits` 为自由键值对；`goal.main.text` 与 `goal.main.close_on_subgoals` 必填；`retirable: false` 锁定角色；`goal_invincible: true` 锁定目标，节点不得失败或搁置，进行中的主线不可被替换。
- `items`：`holder` 可为 `null`。`attributes` 中以 `私密/` 开头的键只对持有者本人可见。

## 存档与恢复

```text
saves/<run>/
  .git/                       # 每个存档独立的 git 仓库
  .gitignore                  # 忽略 run.log 与 *.tmp
  meta.json                   # 存档名、剧本路径、创建时间、已完成步数
  world.json                  # 时钟、步数、世界观、讲述者、容量策略、定时器、触发器
  items.json                  # 全部物品
  characters/<名>.json        # 角色设定、目标树、记忆、位置、属性、等待状态
  locations/<id>.json         # 地点描述、属性、单向邻接关系
  retired/characters/         # 已退场角色归档
  retired/locations/          # 已退场地点归档
  events.jsonl                # 只追加的事件流，系统唯一事实来源
  failure.json                # 仅运行失败时存在，记录失败现场
  run.log                     # 运行日志，不进入 git
```

- 首次创建存档或首次打开旧存档时执行 `git init`。
- 每次落盘执行 `git add -A` 和 `git commit`，提交信息包含步数与世界时间。
- 运行失败时先保存当前世界状态、事件流和 `failure.json`，再退出；`failure.json` 包含异常类型、阶段、消息、堆栈、步数、世界时间与记录时间。
- 下一次成功落盘会删除 `failure.json`；历史失败记录保留在 git 提交中。
- 存档中的 JSON 文件可直接编辑。`resume` 会按编辑后的内容重建世界；悬空引用会报出对应文件与字段。
- 角色退场只移动到 `retired/characters/`，把文件移回 `characters/` 后执行 `resume` 即可恢复。

## 目标树与动态世界

每个角色有一棵目标树：一个主线目标和若干子目标。剧本只写主线；子目标由角色在运行中拆解，或由提取官通过 `add_subgoal` 写入。`requires` 表示并行或串行依赖。

`close_on_subgoals: true` 时，全部子目标达成后主线自动结案；存在失败或挂起状态的子目标时不会误判为全部达成。没有进展的主线会进入导演的待收口清单，连续多个评估周期未解决时自动挂起。目标状态变更以 `goal` 里程碑事件写入事件流。

新增或退场角色、开辟或关闭地点只能通过玩家指令或引擎 API（`add_character`、`retire_character`、`add_location`、`retire_location`、`remove_item`）。提取官只能提交属性、位置、物品流转与目标树变更。

## 信息与感知隔离

- 事件分为 `public` 与 `private`。私密事件只有当事人和被点名对象可见；公开事件对同一地点所有角色可见。
- 只有 `propagation: loud` 的事件能传到 `neighbors` 声明的邻接地点。邻接是单向的；进入提示词时截断到 80 字并加 `（隔处传来）` 前缀。私密事件与普通对话不会传出当前场景。
- 叙事上下文只包含当前场景。要找的人不在场时，正文只能写没找到；对话双方必须同处一个场景。
- 同一房间的不同角落属于同一地点；相同 `room` 在加载配置时报错。

## 错误处理

- 思考、叙事、审校、提取、记忆、导演任一模型调用耗尽重试后失败，本局立即终止。
- 网络瞬态异常按 1/2/4 秒退避重试；格式错误附带报错信息重试；上游硬拦截、模型拒答和空输出会被单独识别，不把拒答文本写回对话。
- 终止前会保存当前世界状态、事件流和 `failure.json`；CLI 输出 `运行终止：...` 并以退出码 1 结束。
- `Ctrl-C` 与错误终止不同：中断发生在节拍边界，未完成的节拍不落盘。

## 项目结构

```text
src/world_engine/
├── schemas.py       # 数据模型与模型输出 Schema
├── state.py         # 带准入校验的世界状态机
├── events.py        # 事件流与感知过滤
├── engine.py        # 节拍推进与场景并行编排
├── simulation/      # 意图收集、叙事合成、审校、状态提取
├── prompts.py       # 共享提示词组装
├── director.py      # 目标判定、张力评估与纠偏
├── scheduling.py    # 确定性调度
├── legislation.py   # 目标拆解校验与宣言结算
├── memory.py        # 记忆追加与压缩
├── store.py         # 存档读写、git 提交与失败记录
├── config.py        # 单文件 JSON 剧本加载
├── llm.py           # 唯一大模型调用边界
├── corpus/          # 静态语料与角色系统提示词
└── cli.py           # Typer 命令行入口
```

## 开发与测试

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run basedpyright
```

测试完全离线：通过 `FakeLLM` 队列预置返回值，不会请求真实 API。

## 许可证

本项目以 [MIT License](LICENSE) 开源。
