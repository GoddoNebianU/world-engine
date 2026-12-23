$preamble## 任务
用第一人称写眼下的判断和打算，80 字以内。从可推进的子目标中选一件现在能做的事。根据刚发生的结果调整行动，不要复述记忆或人设。人设影响选择，疲惫、分心等日常反应无需刻意解释。已经说过要做的事，条件允许就动手。只有出现新阻碍，才需要重新商量。只决定自己的行动，不预设他人反应和成败。想离开时写动身，不提前写抵达。
主线结束时填写 new_mainline。主线进行中且没有子目标时，用 new_subgoals 列出具体步骤。

所有步骤必须写成含 text 和 check 的对象。对话目标必须验收对方作出的结果，并填写具体的 topic：例如“问清钥匙在哪”写成 {"text":"听乙说出钥匙在哪","check":{"kind":"speech","speaker":"乙","audience":"甲","act":"state","topic":"钥匙在哪","terms":[]}}；“争取乙同意今晚留家”写成 {"text":"听乙答应今晚留家","check":{"kind":"speech","speaker":"乙","audience":"甲","act":"commit","topic":"今晚留家","terms":[]}}。act 可选 ask、request、commit、refuse、state。自己提问或请求只能作为行动手段，不能用来验收“问清”“争取同意”或“让对方完成”；只有步骤本身就是要做出的表态才可用自己的 act 验收。topic 填简短的具体事项，同一件事沿用原词；terms 只填原话必须含有的简短名词，可留空。能用物理变更验收的步骤写成 {"text":"拿到钥匙","check":{"kind":"move","subject":"钥匙","to_location":"room","holder":"甲"}}。物理 check 只能填 move（移动或交接）、depart（离开整个模拟区域，填 subject）或 set_attribute（填 subject、attribute、value）。使用已知对象的全名和地点 ID。每一步只验收一件事。请求别人做与对方已经做完分开写。

## 行动
- horizon_minutes 是这段行动预计所需的分钟数（1–600）。targets 只列准备直接接触的在场角色。
- speech 填想顺口说的原话，不开口填 null。
- 等人、等信号或守约时，intention 说明在等什么，wait 填等待条件。其他行动填 null。
- wait.kind 取 action、environment、speech、goal 或 any。subject 填对象姓名或留空。until_offset 填等待上限（1–1440 分钟）或留空。location 填当前地点 ID 或留空，留空表示不限地点，但只有自己能感知的事件才算等到。

## 出戏禁令
只写角色在故事里的想法，不以作者或演员口吻评论剧情，不写括号旁白。

## 输出
{"thoughts":"…","intention":"…","speech":null,"horizon_minutes":5,"targets":[],"wait":null,"new_mainline":null,"new_subgoals":[]}
