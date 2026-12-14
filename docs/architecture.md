# 架构

评测分成两个进程：评测框架持有环境、判定器和记录；智能体进程只看到可见局面、观测与合法动作，它的额外计算经框架提供的计数原语记账。

```mermaid
flowchart LR
  subgraph harness[评测框架进程]
    panel[开局集合] --> loop[对局循环]
    loop <--> env[SimEnv: BalatroCoreEnv]
    env --> proj[可见局面投影]
    loop --> judge[独立判定器]
    loop --> rec[records.jsonl]
  end
  subgraph agentp[智能体进程]
    agent[策略] --> prims[计数原语与单局预算]
  end
  loop -- "BEGIN 智能体种子与预算 / ACT 可见局面、观测与合法动作" --> agent
  agent -- "REPLY 动作、选牌与用量" --> loop
  rec --> report[report / paired / replay]
```

| 模块 | 职责 |
| --- | --- |
| `buckets` | 种子分桶 v1 |
| `panel` | 开局、开发面板的生成与读取、分层子集 |
| `judge` | 独立判定器：从轨迹判定金注通关 |
| `simenv` | 评测设置与模拟器封装层适配，卡死识别，取可见局面与重抽隐藏信息 |
| `visible` | 模拟器侧投影：局面导出到可见局面（白名单） |
| `protocol` | 框架与智能体进程之间的二进制帧 |
| `budget` | 智能体侧的计数原语、单局预算记账、原语之外的墙钟，以及冻结的换算系数 |
| `agent` | 纯模型贪心智能体进程，加载 AnteZero `4475dad` 格式检查点 |
| `harness` | 批量对局、故障处理与重放、计算用量汇总与预算核对、逐开局落盘、续跑校验 |
| `records` | 记录的追加、去重读取和半行修复 |
| `replay` | 凭记录在模拟器上重放 |
| `stats`、`report` | 分层胜率与配对差，报告 |
| `invariance` | 隐藏信息不变性检验：抽取决策点、扰动与比较 |
| `conversion` | 在参照硬件上测定换算系数 |
| `versions` | 模拟器版本：分叉提交与已安装 wheel 的核对 |
| `cli` | `jimbomind` 命令 |
