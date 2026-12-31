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
    agent --> aids[推理辅助：解码器、历史、随机数、自己的封装层环境]
    aids --> prims
  end
  loop -- "BEGIN 智能体种子与预算 / ACT 可见局面、观测与合法动作" --> agent
  agent -- "REPLY 动作、选牌与用量" --> loop
  rec --> report[report / paired / replay / last-hand]
```

| 模块 | 职责 |
| --- | --- |
| `buckets` | 种子分桶 v1 |
| `panel` | 开局、开发面板的生成与读取、分层子集 |
| `judge` | 独立判定器：从轨迹判定金注通关 |
| `simenv` | 评测设置与模拟器封装层适配，卡死识别，取可见局面与重抽隐藏信息，在给定局面上开局与复制环境 |
| `visible` | 模拟器侧投影：局面导出到可见局面（白名单） |
| `protocol` | 框架与智能体进程之间的二进制帧 |
| `budget` | 智能体侧的计数原语、单局预算记账、原语之外的墙钟，以及冻结的换算系数 |
| `agent` | 智能体进程，加载 AnteZero `4475dad` 格式检查点：纯模型贪心，或带推理配置的辅助智能体（每局的历史与随机数在 BEGIN 时新建） |
| `inference` | 推理配置（辅助开关与参数、分配方式、单局预算）的核对与补全，决策类别，三种预算分配，见[推理辅助](inference.md) |
| `search` | 推理辅助：抽样世界、回合内确定化前瞻、小丑排序求解器，全部经计数原语记账 |
| `harness` | 批量对局、故障处理与重放、计算用量汇总与预算核对、逐开局落盘、续跑校验；环境由工厂提供（默认模拟器） |
| `vanilla` | 原版评测的环境：每局一个 Windows 上的原版评测桥，读回局面的投影与智能体输入摘要 |
| `pairing`、`gate` | 原版运行与模拟器运行的逐局配对、归类与第一个分歧点；门槛判定 |
| `formal`、`formal_worker` | 私有批次的两阶段编排、场地选择和续跑；Colab 检验与模拟器整批运行 |
| `claims`、`provenance`、`review_bundle` | 声明判定、外部起点及决策输入清单、复核材料包 |
| `records` | 记录的追加、去重读取和半行修复 |
| `replay` | 凭记录在模拟器上重放 |
| `lasthand` | 末手漏过关诊断：凭记录重放到败局的最后一次出牌，在下界副本与重抽的局面上检验动作层能选出的其他出牌 |
| `stats`、`report` | 分层胜率与配对差，报告 |
| `invariance` | 隐藏信息不变性检验：抽取决策点、扰动与比较 |
| `skeleton` | 智能体侧的解码器：可见局面与网络观测解码成骨架局面，用智能体的随机数补齐隐藏部分；每局的智能体历史，见[搜索用骨架局面](visible-state.md#搜索用骨架局面解码器) |
| `roundtrip` | 解码往返检验：解码、补齐后重新编码与比较，在骨架上推演 |
| `heldout` | 留出批：生成与私有存放、承诺与揭示核对、一次机会登记、两阶段消耗前检查，见[留出批与正式评测前提](heldout.md) |
| `conversion` | 在参照硬件上测定换算系数 |
| `versions` | 模拟器版本：分叉提交与已安装 wheel 的核对 |
| `cli` | `jimbomind` 命令 |
| `train` | 训练驱动：AnteZero 训练循环，按墙钟、里程碑、声明参数点与终点保存检查点，会话内开发面板评测 |
| `runfiles` | 训练运行目录的记录（检查点、段、进度、评测）、留存规则、更新连续性核对与学习曲线；驱动与控制端共用 |
| `colab` | 服务器上的 Colab 控制端（只用标准库）：任务队列、抢卡、从归档准备环境、镜像与 Drive 核对、留存、断线恢复、CU 账本与封顶 |

## JimboMind 智能体（`native/`、`src/jimbomind/own/`）

[JimboMind 智能体](agent.md)独立于上述评测框架，自带测试程序。原生模块使用 Rust 编写，直接链接分叉的 `sim` 底层引擎，并行进行多局对局；Python 部分负责网络、动作选择、推演、训练和统计。

```mermaid
flowchart LR
  table[table：许多局并排] --> strategy[strategy：一局的桌面与可选动作]
  strategy --> odds[odds：回合内的候选打法]
  odds --> scoring[scoring：直接算分]
  strategy -- 执行动作 --> sim[sim 底层引擎]
  odds -- 执行、试打 --> sim
  table -- 桌面、可选动作 --> net[net：主网络]
  net -- 分数、过关概率 --> pick[Python：选动作]
  pick -- 选中的动作 --> table
  table -- 每一步和结局 --> train[train：学习进程]
  train -- 权重 --> net
```

| 模块 | 职责 |
| --- | --- |
| `native/src/table.rs` | 许多局并排：交出桌面和可选动作，执行选中的动作；按要求把摸牌、货架这类运气另发几份；复制正在打的局供推演 |
| `native/src/strategy.rs` | 把一局化成一串决策：桌面上每样东西一个 token，给出可选动作，写明能预先算出的后果；只剩一种选择的步骤直接走掉 |
| `native/src/odds.rs` | 回合内：给出牌和弃牌分类，挑出值得考虑的，估计过关概率；重抽看不见的牌 |
| `native/src/scoring.rs` | 不真打一手，直接算出得分，和 `sim` 打出来的完全相同；算不了的交给 `sim` |
| `native/src/spoils.rs` | 估计出牌、弃牌和留牌能换到的钱 |
| `native/src/search.rs` | `--deals`：回合内的动作在另发的牌上各走一步，重新估计 |
| `native/src/blinds.rs` | 过关概率小网络的练习盲注 |
| `net` | 主网络：给动作打分，并说出过每个盲注的概率 |
| `value` | 从过关概率得出局面价值、训练标签和优势 |
| `muon` | 优化器：transformer 各层的矩阵用 Muon，其余用 AdamW |
| `odds` | 训练回合内估计过关概率的小网络 |
| `train` | 训练主循环：若干对局进程、一个学习进程；用另发的几份减掉运气；存档与续训 |
| `thought` | `--think`：拿不准时在副本上把各个动作往下打一段再选 |
| `native/src/strategy/live.rs` | 接上一个外来的局面：列出当前这一个决策的全部动作和对应的命令，不往下打 |
| `visible_live` | 公开页面：从完整局面生成，检查收到的页面，再由页面补成引擎能用的局面 |
| `public_counts` | 公开计数：从相邻两页和其间的命令推算，可以交出去再接着算 |
| `pages` | 按次序登记一局的页面，核对命令、翻开的牌和计数 |
| `service` | [本地推理服务](service.md)：逐行 JSON 的协议、即时建议和限时推演 |
| `exam` | 固定开局上的胜率、误差和下界 |

`package/build.py` 把服务、原生模块、权重和解释器装成可以搬走的推理包。

## 原版对拍（`parity/`）

`jimbomind-parity` 是独立的 Rust 程序，直接链接分叉的 `sim`（底层引擎与封装层）和 `oracle`（无界面原版），不经 Python。`admission` 把计划中的局分给若干子进程，每个子进程持有一个无界面原版，逐局追加记录；父进程汇总报告。真实客户端那一侧是 Python 脚本 `parity/client/replay.py`，经分叉的桥驱动装了模组的游戏，与 Rust 程序只通过运行目录里的文件交接。原版评测时，`bridge` 作为评测框架的环境运行在 Windows 上，经标准输入输出与 WSL 中的评测框架交换 JSON 行；智能体进程照常由评测框架启动，输入只经框架的协议，不与桥通信。详见[原版对拍](parity.md)。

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
| `bridge` | 原版评测桥：读回原版局面、在读回局面上写出智能体输入、执行智能体的选择并按故障表归类 |
