# 架构

评测分成两个进程：评测框架持有环境、判定器和记录；智能体进程只看到观测与合法动作。

```mermaid
flowchart LR
  subgraph harness[评测框架进程]
    panel[开局集合] --> loop[对局循环]
    loop <--> env[SimEnv: BalatroCoreEnv]
    loop --> judge[独立判定器]
    loop --> rec[records.jsonl]
  end
  loop -- "BEGIN 智能体种子 / ACT 观测与合法动作" --> agent[智能体进程]
  agent -- "REPLY 动作与选牌" --> loop
  rec --> report[report / paired / replay]
```

| 模块 | 职责 |
| --- | --- |
| `buckets` | 种子分桶 v1 |
| `panel` | 开局、开发面板的生成与读取、分层子集 |
| `judge` | 独立判定器：从轨迹判定金注通关 |
| `simenv` | 评测设置与模拟器封装层适配，卡死识别 |
| `protocol` | 框架与智能体进程之间的二进制帧 |
| `agent` | 纯模型贪心智能体进程，加载 AnteZero `4475dad` 格式检查点 |
| `harness` | 批量对局、故障处理与重放、逐开局落盘、续跑校验 |
| `records` | 记录的追加、去重读取和半行修复 |
| `replay` | 凭记录在模拟器上重放 |
| `stats`、`report` | 分层胜率与配对差，报告 |
| `versions` | 模拟器版本：上游提交与已安装 wheel 的核对 |
| `cli` | `jimbomind` 命令 |
