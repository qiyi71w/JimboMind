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
| `heldout` | 留出批：生成与私有存放、承诺与揭示核对、一次机会登记、两阶段消耗前检查，见[留出批与正式评测前提](heldout.md) |
| `conversion` | 在参照硬件上测定换算系数 |
| `versions` | 模拟器版本：分叉提交与已安装 wheel 的核对 |
| `cli` | `jimbomind` 命令 |
| `train` | 训练驱动：AnteZero 训练循环，按墙钟、里程碑、声明参数点与终点保存检查点，会话内开发面板评测 |
| `runfiles` | 训练运行目录的记录（检查点、段、进度、评测）、留存规则、更新连续性核对与学习曲线；驱动与控制端共用 |
| `colab` | 服务器上的 Colab 控制端（只用标准库）：任务队列、抢卡、从归档准备环境、镜像与 Drive 核对、留存、断线恢复、CU 账本与封顶，见 [Colab 训练与运行器](colab.md) |

## 原版对拍（`parity/`）

`jimbomind-parity` 是独立的 Rust 程序，直接链接分叉的 `sim`（底层引擎与封装层）和 `oracle`（无界面原版），不经 Python。`admission` 把计划中的局分给若干子进程，每个子进程持有一个无界面原版，逐局追加记录；父进程汇总报告。真实客户端那一侧是 Python 脚本 `parity/client/replay.py`，经分叉的桥驱动装了模组的游戏，与 Rust 程序只通过运行目录里的文件交接。详见[原版对拍](parity.md)。

| 模块 | 职责 |
| --- | --- |
| `plan` | 准入对拍的计划：各牌组、两半的局，种子与驱动种子 |
| `vanilla`、`vanilla_legal.lua` | 无界面原版：执行命令、读取原版合法动作 |
| `duo` | 底层引擎与原版逐命令同步比较：局面、时间线顺序、合法动作集合、两侧判定器 |
| `judge` | 独立判定器（与 `jimbomind` 同一规则） |
| `engine_half` | 底层引擎一半：随机测试策略加随机注入 |
| `wrapper`、`wrapper_half` | 封装层一半：封装层选项到底层动作的映射、随机驱动、脚本读取与执行核对 |
| `hidden` | 封装层观测的隐藏信息检验（含不隐藏暗牌的对照） |
| `diag` | 封装层诊断：表达不出的动作、死局、小丑重排 |
| `proxy` | 在评测运行的记录上统计封装层诊断（底层引擎代理） |
| `report` | 准入对拍报告与诊断汇总 |
| `fixtures`、`fixtures.lua` | 残局夹具：在原版里编辑游戏写出的存档、按继续存档的方式载入，以及三层检查 |
| `smoke` | 真实客户端冒烟的原版一侧：计划与随机对局 |
| `games` | 交给真实客户端重放的各局：历史、两侧逐步局面 |
| `client` | 两侧逐步局面的比较、判定与差异模式汇总 |
