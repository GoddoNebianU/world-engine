# world-engine

[English](README.en.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pydantic](https://img.shields.io/badge/Pydantic-2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)

多智能体世界模拟与角色扮演引擎。世界状态完全结构化，事件流只追加，大模型输出全部经过 Pydantic Schema 校验。

![命令行帮助](screenshots/help-zh.png)

## 简介

四个模型角色负责故事推进。引擎负责调度时间、校验变更和保存结果。

- **思考者**根据自己的经历、目标和所见所闻提出行动。
- **裁决者**结合同时发生的行动，提交发言、对话对象、可见性、耗时和物理变更。
- **叙事者**把通过校验的公开事实写成正文。正文只供阅读。
- **导演**引用公开记录评估目标和张力，必要时下发纠偏指令。

时间推进、定时事件、等待唤醒、目标里程碑、场景描述更新等环节全部由确定性代码执行。角色名册与世界地图对大模型封闭：新增角色、开辟地点只能通过玩家指令或引擎 API。

## 核心特性

- **结构化世界状态**：角色、地点、物品、目标树、定时器与触发器全部是可校验的数据模型。
- **事件溯源**：`events.jsonl` 只追加、不修改，记录每拍的结果和听众。
- **唯一准入关卡**：所有状态变更都经过 `state.apply_change`，被拒绝的变更不会留下副作用。
- **多场景并行**：同一节拍内不同场景的裁决并行执行，同一场景就绪角色同拍宣言。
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
5. **并行裁决**。每个地点分别提交一份 `SceneDecision`。所有场景以拍首位置为准，先说话，再按序执行变更。
6. **准入检查**。引擎按地点 ID 排序，在副本上预演变更。检查说话人、对话对象、物品归属、出口连通与转场次数。被拒的场景可以修订一次，再次失败则撤销整拍。
7. **落账与成文**。引擎根据公开发言和通过 `state.apply_change` 的变更构造公开记录。叙事者据此成文。只有 `visibility: private` 的私语单独保存；到达事件在本拍末追加。
8. **维护**。每人只记录事件发生时能感知的事实。超过 `cap` 时才调用模型压缩。引擎用已生效的变更和角色听到的原话核对目标。导演可以评估张力、建议失败或搁置，不能判定完成。导演的全局评语和纠偏原文不进入角色提示词。维护失败时保存已完成的节拍。

## 如何核对一段剧情

例如有人说“我马上开车走”。查阅 `events.jsonl` 中的 `result` 可确认他讲过这句话。只有 `effects` 中实际出现该角色的 `depart`，才表示他离开模拟区域。物品变更的 `actor` 指明谁实际操作，等待该人行动的目击者据此唤醒。角色跨地点用 `move`，只能沿当前地点的 `exits` 直接前往，已持有的物品自动同行。剧本可在出口地点设置 `"attributes": {"出口": "是"}`，限制其他地点直接离场。

- `prose` 只供读者阅读；`result` 是公开记录的事实来源。
- `present_names`、`nearby_names` 固定当时的听众，空数组表示无人。私语使用私有 `speech` 事件。
- 记忆的 `source_ids` 对应从 1 开始的事件序号。读档时检查越界和越权引用；初始记忆没有来源，运行期记忆必须引用有效来源。完整存档和运行日志包含私密内容。

## 剧本配置

每个剧本是 `configs/` 下的一个 JSON 文件，文件名即配置名，例如 `configs/cafe.json`。所有字段必须出现；允许显式 `null`、`[]`、`{}`，但禁止省略字段，禁止在加载器中补默认值。未知字段会被拒绝。

| 剧本 | 开场 |
|---|---|
| [cafe](configs/cafe.json) | 一句被剪短的采访引发侵吞善款的指控。四个人要在正片上线前核清事实，保护受助者。 |
| [初雪与来客](configs/初雪与来客.json) | 十二辆粮车等着换马。押粮人拿着旧契，城主另有承诺，北路巡逻队长带回了断桥的消息。 |
| [宵禁与钟声](configs/宵禁与钟声.json) | 赶在午夜前还书能免去处分，也会让一笔逾期五十年的借阅记录从公示板上消失。 |
| [多摆一副碗筷](configs/多摆一副碗筷.json) | 沃尔特提前回家，撞见斯凯勒和泰德接吻。跟在身后的汉克和玛丽只想知道婴儿床要往哪儿搬。 |

### 最小剧本示例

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
      "neighbors": [],
      "exits": []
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
        },
        "steps": [
          {
            "text": "找回缺页的手稿。",
            "check": {
              "kind": "move",
              "subject": "缺页的手稿",
              "to_location": "cafe_main",
              "holder": "福尔摩斯"
            }
          }
        ]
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
- `dynamics`：角色、地点、物品的数量上限，`null` 表示不限；`item_lifecycle` 控制裁决者能否增删物品。
- `story`：`arc` 是只给导演看的剧情脊柱；`timers` 是到点触发的环境事件；`triggers` 是按事件条件触发的一次性事件；`casting` 是角色走向提示。`timers` 与 `triggers` 的 `id` 共享命名空间。
- `locations`：`id` 唯一；`room` 用于阻止同一物理房间拆成多个地点，重复会报错；`neighbors` 是单向听觉邻接；`exits` 是角色可直接前往的地点列表；`attributes` 中的 `留场原因` 会注入叙事，说明角色暂时不能离开的现实原因。
- `characters`：`speech_style` 可为 `null`；`memories` 是初始长期记忆；`traits` 为自由键值对；`goal.main.text`、`goal.main.close_on_subgoals` 与 `goal.steps` 必填，每个步骤都必须包含 `text` 与 `check`；`retirable: false` 锁定角色；`goal_invincible: true` 锁定目标，节点不得失败或搁置，进行中的主线不可被替换。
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
  locations/<id>.json         # 地点描述、属性、单向听觉邻接与行走出口
  retired/characters/         # 已退场角色归档
  retired/locations/          # 已退场地点归档
  events.jsonl                # 只追加的事件流
  failure.json                # 仅运行失败时存在，记录失败现场
  run.log                     # 运行日志，不进入 git
```

- 创建存档时执行 `git init`；打开存档要求 `meta.json`、`world.json`、`items.json`、`events.jsonl`、`.git` 与 `.gitignore` 齐全。
- 每次落盘执行 `git add -A` 和 `git commit`，提交信息包含步数与世界时间。
- 运行失败时先保存当前世界状态、事件流和 `failure.json`，再退出；`failure.json` 包含异常类型、阶段、消息、堆栈、步数、世界时间与记录时间。
- 下一次成功落盘会删除 `failure.json`；历史失败记录保留在 git 提交中。
- 存档中的 JSON 文件可直接编辑。`resume` 会按编辑后的内容重建世界；悬空引用会报出对应文件与字段。
- 角色退场只移动到 `retired/characters/`，把文件移回 `characters/` 后执行 `resume` 即可恢复。

## 目标树与动态世界

每个角色有一棵目标树：一个主线目标和至少一个子目标。剧本必须在 `goal.steps` 中预设初始步骤，每个步骤都包含 `text` 和 `check`；运行期新立的主线仍由角色在下一拍补齐步骤。`requires` 表示并行或串行依赖。

例如，以下条件要求乙听到甲在同一句承诺中提及两个词组。`topic` 精确限定议题，`terms` 仍须全部命中；对话目标必须填写具体 `topic`。公开台词由现场所有角色听见，私语只对双方有效。这里检验的是承诺本身，实际交付还需单独的物品移动条件。

```json
{"text":"向乙承诺归还钥匙","check":{"kind":"speech","speaker":"甲","audience":"乙","act":"commit","topic":"归还钥匙","terms":["还","钥匙"]}}
```

问清、争取同意或要求对方完成时，验收的是对方的回答、承诺或实际变更，不能把提问方自己的 `ask` / `request` 当作完成。发言协议用 `addressee` 表示对话对象、`visibility` 表示公开或私语；公开点名发言仍进入公开正文。

物理条件支持移动、离场和属性变化。移动物品时可用 `container` 指定容器。内容物随容器移动，禁止循环嵌套。对话去重检查最近 60 条事件，按听众、原话和话题判断。换听众或改变决定可以再次发言。

`close_on_subgoals: true` 时，全部子目标达成后主线自动结案；存在失败或挂起状态的子目标时不会误判为全部达成。没有进展的主线会进入导演的待收口清单，连续多个评估周期未解决时自动挂起。目标状态变更以 `goal` 里程碑事件写入事件流。

新增或退场角色、开辟或关闭地点只能通过玩家指令或引擎 API（`add_character`、`retire_character`、`add_location`、`retire_location`、`remove_item`）。裁决者只能提交场内属性、移动、离场和物品变更。

## 信息与感知隔离

- 事件分为 `public` 与 `private`。私密事件只有当事人和被点名对象可见；公开事件对同一地点所有角色可见。
- 只有 `propagation: loud` 的事件能传到 `neighbors` 声明的邻接地点。邻接是单向的；进入提示词时截断到 80 字并加 `（隔处传来）` 前缀。私密事件与普通对话不会传出当前场景。
- 叙事上下文只包含当前场景。要找的人不在场时，正文只能写没找到；对话双方必须同处一个场景。
- 同一房间的不同角落属于同一地点；相同 `room` 在加载配置时报错。

## 错误处理

- 思考、裁决、叙事、记忆压缩、导演任一模型调用耗尽重试后失败，本局立即终止。
- 单请求上限 65 秒，含重试总预算 150 秒。网络瞬态异常按 1/2/4 秒退避重试；格式错误附带报错信息重试；上游硬拦截、模型拒答和空输出会被单独识别，不把拒答文本写回对话。
- 终止前会保存当前世界状态、事件流和 `failure.json`；CLI 输出 `运行终止：...` 并以退出码 1 结束。
- `Ctrl-C` 与错误终止不同：中断发生在节拍边界，未完成的节拍不落盘。

## 项目结构

```text
src/world_engine/
├── schemas.py       # 数据模型与模型输出 Schema
├── state.py         # 带准入校验的世界状态机
├── events.py        # 事件流与感知过滤
├── engine.py        # 节拍推进与场景并行编排
├── simulation/      # 意图收集、场景裁决、正文渲染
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
