# `world_engine` 包内导览

全局编码规范、常用命令与禁止事项见项目根目录 `AGENTS.md`。

## 模块分层（按导入依赖方向排列）

```
schemas.py     仅依赖 Pydantic；定义数据模型（世界观 / 讲述者 / 目标树 / 容量上限 / 策略开关）、大模型输出结构与 12 种 StateChange（frozen + extra=forbid）
state.py       ← schemas；WorldState 状态机：apply_change 按 Entity / Goal / Roster / Timer 四类分发，是状态变更的唯一准入关卡；地点 description 更新同样走 set_attribute
events.py      ← schemas + state；只追加事件流（action / environment / speech / goal / narrative）、goal_milestone_event、event_visible_to 感知过滤（public / private；loud 事件对 neighbors 可见，render_events 截断至 80 字并加“（隔处传来）”前缀；narrative 重放只含在场宣言）
memory.py      ← state；角色记忆追加与超限摘要压缩
scheduling.py  ← events + schemas + state；确定性调度：next_boundary、fire_due_timers、fire_world_triggers、wake_due_waiters、wake_matching_waiters，不调用大模型
director.py    ← events + schemas；目标判定与里程碑（settle_goal_change）、待收口主线（pending_resolutions）、死胡同主线挂起（enforce_exhausted_mains）、意图纠偏（apply_director_verdict）
llm.py         唯一大模型调用点（LangChain）；格式错误附带报错重试，网络异常按 1/2/4 秒退避；_rejection 识别硬拦截、拒答与空输出，抛出带 kind 的 LLMFormatError；_clean_json 剥离 Markdown 围栏；register_low_effort 维护低推理档位注册表；LLM 端点、模型与档位由 LLMSettings 注入
corpus/        静态语料：输出协议、防跳戏规范与五个角色的系统提示词；load_text 读取，render 插值
prompts.py     ← events + corpus；提示词构造：防跳戏、三类定向重试、想法与意图、批量记忆、导演评估、目标树、讲述者、变更菜单；公开 stable_preamble / scene_text / events_text / public_characters_text
legislation.py ← prompts + schemas + state；目标拆解校验与宣言结算：legislative_mandate、stash_legislation、settle_declaration（等待或延续意图）
simulation/    ← prompts + llm + schemas + state；intentions 聚合意图 → narrator 合成叙事 → reviewer 审校（违规时重写并复审）→ extractor 提取变更；pipeline 编排。任一阶段失败抛 EngineAbortedError，不修改状态
config.py      ← schemas；读取单个 configs/<名>.json，校验必填字段、引用、容量与一房一场景，组装 WorldConfig；配置层无默认值；LLMSettings 默认对接 OpenAI 兼容接口
store.py       ← events + state；目录式存档读写、原子写入、git init/commit、failure.json；resume 时重建世界并校验悬空引用
upkeep.py      ← director + memory + prompts；记忆生成与导演评估并行执行，任一路失败抛 EngineAbortedError
engine.py      ← 汇总上述模块；节拍主循环、多场景并行、提取变更准入落账、策略过滤与动态增删 API；调度委托 scheduling，目标立法委托 legislation，目标判定与纠偏委托 director
cli.py         ← config + engine + store + llm；Typer 入口：run / resume / --forever / SIGINT / 交互指令 / LLM 端点与模型选项；meta.config_path 保存绝对路径
```

## 常见改动入口

| 改动需求 | 对应入口 |
|---|---|
| 新增 LLM 输出结构或数据模型 | `schemas.py` 添加 `frozen=True` 模型；扩充 `StateChange` 时同步 `state.py` 的三处 `match` 与 `engine._change_subject` |
| 调整目标树机制 | `schemas.GoalTree` + `state._apply_goal_change` + `prompts.render_goal_tree`；角色强保护由 `config.CharacterSpec.goal_invincible` → `state.CharacterState.goal_invincible` → `state._apply_update_goal` / `_apply_add_subgoal` / `_apply_set_mainline` 约束 |
| 调整时间调度或节拍节奏 | `scheduling.py`（时间边界 / 定时器 / 触发器 / 等待唤醒）、`engine.advance`、`_run_beat` |
| 调整讲述者机制 | `config._RawStoryteller` + `prompts._storyteller_text`（随系统前缀注入）+ `store` 的 `world.json` 快照；`corpus/roles/` 中三处提示词约束 |
| 调整感知与可见性 | `events.event_visible_to`（由 `perceive` 与 `upkeep` 记忆生成调用） |
| 调整导演判定与纠偏 | `director.apply_director_verdict`、`prompts.director_messages`、`prompts._intent_alignment_text`；纠偏在 `engine._gather_declarations` 消费后清空 |
| 调整行动意图提示词 | `corpus/roles/director.md`、`corpus/roles/deliberation.md` |
| 新增世界策略开关 | `schemas.WorldPolicies` + `config.DynamicsSettings` + `engine._arbiter_allowed` + `prompts` 变更菜单 |
| 编写新剧本 | 在 `configs/<配置名>.json` 写完整 JSON；所有字段必填，空值用 `null`/`[]`/`{}`，所有内容内联在同一个文件 |
| 设置场景留场阻碍 | 地点 `attributes` 填写 `留场原因`（`schemas.HOLD_ATTRIBUTE`），narrator 注入“留场情形” |
| 调整存档结构 | `store.py`（`world.json` / `items.json` / `characters/` / `locations/` / `retired/` / `events.jsonl` / `failure.json` / git 提交） |

## 包内运行细则

- **失败策略**：思考、叙事、审校、提取、记忆、导演任一阶段失败都抛 `EngineAbortedError`，由 `Engine.run` 保存状态、事件流和 `failure.json`，再终止本局。没有局部跳过路径。
- **并发点**：同拍需重新思考的角色并行调用；不同场景的叙事模拟并行；拍后记忆与导演评估并行。
- **确定性顺序**：重新思考的角色按姓名码点排序；场景按地点 ID 排序；`narrative.influenced_names` 按码点排序；记忆按角色声明顺序落账。玩家注入的意图替换思考调用，不接受导演纠偏。提取耗时统一推进全体宣言者时钟（非正数按 1 分钟计）。
- **配置组织**：一个 `configs/<名>.json` 即一个完整剧本；字段全部内联，加载器不补默认值。
- **提示词与 Schema 双重兜底**：提示词中的行为约束与 Pydantic Schema 必须同步修改。提取与导演提示词附带目标树；`update_goal` / `progress.node` 必须取自目标树节点 ID。受保护角色的目标树带「目标受保护」标记，导演与提取提示词同步声明其节点不得失败或搁置、进行中的主线不可替换。导演提示词还包含张力基线、`act_above`、当前意图对照与剧情简报；剧情简报不得通过 `progress.note` 泄露给角色。
