# 评测

`jimbomind eval` 在模拟器上用纯模型贪心跑一个开局集合，逐开局写记录；`report`、`paired`、`replay` 读这些记录。术语以[术语表](../GLOSSARY.md)为准。

## 种子分桶 v1

种子字符串按 UTF-8 编码后取 SHA-256，首字节小于 `0x10` 的属于保留桶（约 1/16），其余属于训练桶。规则固定，改动即为新版本。

- 实现：`jimbomind.buckets`；命令 `jimbomind bucket <seed>...` 输出每个种子所属的桶。
- 测试向量：[`src/jimbomind/data/buckets-v1-vectors.json`](../src/jimbomind/data/buckets-v1-vectors.json)，每桶至少 20 个，另含空串和非 ASCII 字符串，写有完整 SHA-256，供其他实现核对。

## 开局与开发面板 v1

开局是金注下的（牌组，种子），ID 写作 `<牌组>/<种子>`，例如 `b_red/SY6BCN2F`。

开发面板 v1（[`src/jimbomind/data/dev-panel-v1.json`](../src/jimbomind/data/dev-panel-v1.json)）共 3,000 个开局，每副牌组 200 个：

- 种子由 8 个原版种子字符（数字与大写字母，不含 `0` 和 `O`）组成，从固定的散列流 `jimbomind/dev-panel-v1` 中按顺序抽取，只取保留桶。
- 排除 AnteZero `4475dad` 人类起始池 30 局录像的种子（取自录像文件名，见 [`human-pool-seeds-4475dad.json`](../src/jimbomind/data/human-pool-seeds-4475dad.json)），不分牌组。
- 同一面板内种子不重复，也不跨牌组复用。第 k 个被接受的种子分给第 `k mod 15` 副牌组。
- `jimbomind panel` 能逐字节重新生成这份清单。

分层子集取每副牌组的前 N 个开局（`--per-deck N`），按面板顺序排列。

## 运行设置

| 设置 | 取值 |
| --- | --- |
| 环境 | AnteZero 训练用的封装层 `antezero_sim.BalatroCoreEnv`，金注 |
| 暗牌 | 始终隐藏（`obs_hide_face_down`） |
| `disable_softlocks` | 关闭。`--disable-softlocks` 只用于打开它的对照读数 |
| 终局 | 通关即止，不进无尽模式 |
| 动作上限 | 每局 3,000 个动作（`--action-limit`） |
| 屏蔽无效重排 | 默认关闭，`--reorder-mask` 打开 |
| 智能体 | 纯模型贪心：每个决策一次网络前向，取概率最高的合法动作，再逐张取概率最高的牌；CUDA 上按 bfloat16 autocast 运行，与 AnteZero 自带的贪心评测相同 |

## 独立判定器

判定器只读轨迹：起始底注，以及每一步之后的底注和这一步结束的回合数（环境的 `ante` 与 `blinds`）。某一步结束了第 8 底注的 Boss 回合、且未进入游戏结束，这局就是金注通关。

游戏只在 Boss 回合结束且未进入游戏结束时把底注加一（`end_round` 中的 `ease_ante(1)`）。因此，判定规则是：某一步结束了一个回合，并且底注从 8 变为 9。由此得到：

- 输给最终 Boss：这一步不结束回合，底注也不变，判负。环境自带的胜负标志即使为真也不影响结果。
- Mr. Bones 免死：回合照常结束、底注加一，判通关。
- 通关后在无尽模式失败：通关已经发生，仍判通关。

判定器不读任何环境自带的胜负标志。终局底注记录最后一步之后的底注，通关局为 9。

## 进程隔离

智能体在独立进程中运行，通过标准输入输出与评测框架交换二进制帧（`jimbomind.protocol`）。它收到的只有：

- 每个决策的网络观测（`obs`、`sel`）和合法动作（动作掩码、选牌规格、手牌上下文）；
- 每局开始时一个供它自己使用的随机数种子。该种子是 HMAC-SHA256(评测盐, `agent/<开局序号>`)，与游戏种子无关。

智能体进程以空的临时目录为工作目录启动，只继承白名单中的环境变量（`PATH`、`HOME`、`LANG`、`LC_ALL`、`LD_LIBRARY_PATH`、`CUDA_VISIBLE_DEVICES`、`PYTHONPATH`、`VIRTUAL_ENV`、`TMPDIR`）。启动参数只有检查点路径、设备和 autocast 设置。环境句柄、游戏种子和随机状态都留在评测框架进程里。

## 结局与故障

| 结局 | 判定 | 计入 | 重放 |
| --- | --- | --- | --- |
| 通关 | 判定器判定 | 胜 | — |
| 落败 | 环境结束对局，判定器未判通关 | 负 | 不重放 |
| 卡死 | 落败的一种：封装层已无合法动作，或对局停在离不开的卡包里；记录中 `softlock` 为真 | 负 | 不重放 |
| 智能体故障 | 非法动作；智能体进程崩溃、超时或回复格式错误；达到动作上限仍未结束 | 负，按类别单列 | 不重放 |
| 环境故障 | 模拟器调用抛出异常 | 负，单列，保留每次失败信息供登记缺陷 | 从头确定性重放，至多 2 次 |

智能体进程崩溃时，正在进行的各局都计为智能体故障，框架重启智能体继续未开始的开局。分母不缩小：开局集合中的每个开局都恰好有一条记录。

## 逐开局记录与续跑

每局结束时，向运行目录的 `records.jsonl` 追加一行并同步到磁盘。每行包含：

- 开局（ID、牌组、种子、面板与序号），判定器给出的胜负（`won`），终局底注，结局与卡死标记；
- 故障类别和信息、重放次数与每次失败信息、是否超出动作上限；
- 动作数，以及含选牌的完整动作序列；
- 计算用量：决策数与首次前向数；纯模型不调用任何计入预算的原语，预算项为 0；
- 墙钟（批量对局时为该局开始到结束的经过时间）；
- 智能体标识：权重哈希、模型配置、推理配置、声明预算、换算系数，以及 GPU 型号；
- 绑定字段：模拟器版本（上游提交与已安装 wheel 的 SHA-256）、动作层配置（含 `reorder_mask`）、评测设置。

`run.json` 记下这次评测的绑定字段、开局集合哈希、评测盐和智能体标识。对同一目录再次执行同一条命令即为续跑：只补跑没有记录的开局；如果绑定字段、评测盐或智能体标识不同，命令拒绝运行。中断留下的半行在续跑前截掉。读取时按开局 ID 去重，同一开局只保留第一条记录。

模拟器版本由 `--sim-wheel` 给出的 wheel 确定：框架先逐文件核对已安装的 `antezero_sim` 与这个 wheel 一致，再把它的 SHA-256 写进记录。

## 重放

自然结束的局（通关、落败、卡死）可以只凭记录重放：用记录中的开局和评测设置新开一局，依次执行记录的动作，再由判定器判定。`jimbomind replay <run> --sim-wheel <wheel>` 逐局比较结局、胜负、终局底注、卡死标记和动作数。模拟器版本与记录不同时，命令拒绝重放。故障局不保证能重放出相同的终局。

## 统计

统计单位是开局，区间只含开局抽样误差。

- 全牌组金注胜率取 15 副牌组胜率的算术平均。方差按牌组分层：Var = Σ_d s_d² / n_d / 15²，其中 s_d² 是该牌组 0/1 结果的样本方差（分母 n_d − 1）。95% 区间用正态近似。每副牌组至少要有 2 局。
- 两次运行在同一批开局上比较时，取逐局差值（−1、0、1），按同样方式分层。两次运行的开局集合必须完全相同。
- 报告列出各牌组的局数、胜局数与胜率，以及超出动作上限的局数、各类智能体故障数、环境故障列表、卡死数和重放过的局数。运行未完成时不给全牌组估计。

## 命令

```bash
jimbomind eval --checkpoint CKPT --sim-wheel WHEEL --out RUN [--per-deck N] [--batch 256] \
  [--device auto|cpu|cuda] [--autocast auto|bf16|none] [--salt HEX] [--action-limit 3000] \
  [--disable-softlocks] [--reorder-mask]
jimbomind report RUN [--json]
jimbomind paired RUN_A RUN_B [--json]
jimbomind replay RUN --sim-wheel WHEEL [--ids ID ...] [--verbose]
jimbomind panel [--out FILE]
jimbomind init-checkpoint --out FILE [--seed N]
jimbomind bucket SEED ...
```

- `--checkpoint` 可以是训练器的 `ckpt.pt`、`model.pt`，也可以是运行目录（优先取 `model.pt`）。
- `eval` 结束时把报告写入 `RUN/report.json` 并打印摘要。
- `init-checkpoint` 写出 AnteZero 基线形状（d256 × 6 层 × 8 头，HL-Gauss 64 档价值头）的随机初始化检查点，格式与训练器的 `model.pt` 相同，用于工程冒烟。
