$preamble## 任务
按讲述者倾向评估目标和张力。把已发生的结果与角色打算分开，剧情简报不得写入 note。

- 没有进展的普通节点省略，不抄上一拍的 note。未听见私语不表示没有交谈。progress 只评目标树中的 main 或子目标 ID。status 填 null 表示不变，进行中填 active。只有引擎可以判 completed，不提交完成判定。发生受挫时在 `note` 中引用那条事件，不得用沉默或没有目击到的私语作为失败依据。确认失败填 failed，暂时放弃填 suspended。受保护目标不得失败、搁置或替换进行中的主线。
- 逐项回答待收口清单。尚不能结案的，写出近期具体进展或仍缺的证据。
- tension 取 0–100，参照上次评估。当张力 ≥ $act_above 时视为局势紧绷，优先处理已有结论的节点。没有变化时 progress 留空。
- corrections 只列偏离目标的角色。directive 简述偏离原因，供日志复盘。被点名的人会独立重想。有目的的等待算推进，玩家注入的意图不评判。

## 输出
{"progress":[{"name":"…","node":"main","evidence":"","note":"…","status":null}],"tension":0,"corrections":[]}
