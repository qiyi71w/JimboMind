# Colab 训练与运行器

训练在 Colab 单卡运行时上进行。一台常开的服务器跑控制端（`python3 -m jimbomind.colab`，只用标准库）：每个 Colab 账号一个控制端、一个任务队列，同一账号同一时刻只跑一件任务；两个账号的控制端可以同时跑互不依赖的任务，共用一本 CU 账本和封顶。运行时上跑训练驱动（`python -m jimbomind.train`）或一次评测。

会话、镜像与续训的做法借鉴自 NeowMind 的 Colab 控制端（MIT 许可，版权归其作者）；运行名、目录、镜像目标、训练入口和检查点约定是本项目自己的。

```mermaid
flowchart LR
  subgraph rt[Colab 运行时]
    drv[训练驱动] --> run["runs/&lt;运行名&gt;"]
    drv -- 每 1,000 次更新与终点 --> ev[开发面板评测]
  end
  subgraph srv[服务器]
    ctl[控制端] --> mir[运行目录的镜像]
    ctl --> led[(CU 账本)]
  end
  run -- rsync，每个新检查点及定时 --> mir
  mir -- rclone，核对 SHA-256 --> drive[(Google Drive runs/&lt;运行名&gt;)]
  mir -- 新会话放回 --> run
  arc[(Drive archive/)] -- 代码包与 wheel，两端核对 SHA-256 --> rt
```

## 归档

运行时只从归档安装，不在会话里编译。归档在 Drive 的 `archive/` 下，`archive/manifest.json` 记每个文件的 SHA-256：

- 模拟器 wheel（`wheels/<分叉短提交>/…whl`）：本机按[安装与更新](install.md)构建，上传时核对 Drive 报告的 SHA-256。同一提交重新构建的 wheel 哈希不同，所以只归档、只安装保存下来的那一份。
- 代码包（`code/jimbomind-<提交前 12 位>.tar.gz`）：本仓库某个提交的全部跟踪文件，加上分叉钉定提交的 `agent/`（训练器代码、基线配置、嵌入初值表、人类起始池）和该提交的 MIT 许可（包内 `agent/LICENSE`）。`bundle` 只打已提交的 HEAD，工作树有未提交改动时拒绝。
- 评测输入的检查点、训练种子样本等其他私有文件。

```bash
python -m jimbomind.colab bundle --fork <分叉 checkout> --out <目录>
python -m jimbomind.colab archive-put --drive <remote>:<路径> --dir code <代码包>
python -m jimbomind.colab archive-put --drive <remote>:<路径> --dir wheels/<分叉短提交> <wheel>
python3 -m jimbomind.colab archive-get --config <控制端配置> <归档内路径>...   # 服务器上，取到 packages/ 并核对
```

控制端每次把包发往运行时之前，先核对服务器上那份的 SHA-256 与归档清单一致；运行时收到后再核对一次，不一致就删掉并报错。环境按代码包的哈希建在运行时的 `env/<哈希>/` 下：uv 建 Python 3.12 虚拟环境，装 `torch==2.15.0+cu132`、numpy、pyyaml、zstandard，再不带依赖地装 wheel、`agent/` 和本项目。同一会话里同一代码包只装一次。

## 训练驱动

```bash
python -m jimbomind.train --spec run.json --runs <目录> --agent-dir <分叉>/agent --sim-wheel <wheel>
```

训练循环就是分叉 `antezero_agent` 的训练循环，训练器代码不改；驱动只接管保存、评测和运行记录。运行说明（JSON）给出运行名、AnteZero 配置文件（相对 `--agent-dir`）及 `key=value` 覆盖项、目标更新数，以及：

| 项 | 默认 | 含义 |
| --- | --- | --- |
| `checkpoint_minutes` | 30 | 距上次保存满这么多分钟墙钟时保存一次 |
| `milestone_every` | 1000 | 每这么多次更新保存一个里程碑 |
| `declared_updates` | 无 | 运行配置中声明要保留的参数点，例如 `[8800, 8900, 9000]` |
| `eval.every`、`eval.at_end` | 1000、是 | 在这些更新和终点做开发面板评测，两者重合时只做一次；要评测的更新没有别的保存原因时也存一个检查点 |
| `eval.per_deck`、`eval.batch` | 全面板、256 | 评测用的分层子集和批大小 |
| `eval.softlocks_on_at_end` | 否 | 终点的例行评测之后，用同一检查点打开 `disable_softlocks` 再测一遍（首段放行用的对照读数）；须与 `eval.at_end` 同开，否则终点只有这一遍、没有例行读数 |
| `average` | 无 | 终点的例行评测之后，把这些更新的检查点等权平均成一个网络再测一遍（均化版），例如 `[8800, 8900, 9000]`；每个更新都须是声明的参数点、里程碑或终点，至少两个 |
| `source` | 无 | 从另一次运行的检查点起步：`{"run", "update", "sha256"}`，由控制端按任务的 `source` 填写 |
| `eval.source` | 否 | 起训前在本次运行的模拟器上，对源检查点做一次例行评测；用于源运行的读数出自另一个模拟器版本的情况。只能用于带 `source` 的运行 |
| `early_stop` | 无 | 提前停止：`{"from", "lag", "patience"}`（`patience` 默认 2），见下文 |

- 检查点即训练器的 `ckpt.pt`：模型、优化器、算法状态（学习率与 KL 调节）、计数器、环境的下一个开局种子（`next_seed`）、课程与完成表。每次保存另硬链接一份到 `ckpts/ckpt_uNNNNN.pt`，并在 `checkpoints.jsonl` 记下更新数、步数、`next_seed`、SHA-256、保存原因和日志偏移（当时 `log.csv` 的行数与字节数）。
- 训练器自带的贪心评测、留存副本和 W&B 都关掉；学习率与起始池退火仍按配置的完整排程（基线为 20,000 次更新）计算，驱动到目标更新数就停。
- 续训：同一条命令重跑即从 `ckpt.pt` 续训，训练器丢掉 `log.csv` 中检查点之后的行。每次启动在 `segments.jsonl` 记一条起点（更新数、`next_seed`、日志行数、GPU、torch），正常停下时记一条终点（原因、显存峰值）；`progress.csv` 记每次更新的时刻和含起始池的训练胜率（见[学习曲线](#学习曲线)）。
- 从另一次运行的检查点起步（分叉续训）：首次启动前，源检查点要以 `ckpt.pt` 放在新运行目录里（Colab 上由控制端放）。驱动核对它的 SHA-256 和更新数，把它记为本运行的第一个检查点（保存原因 `source`），之后与续训相同：模型、优化器、学习率进度与 KL 调节状态、计数器和开局游标都从它恢复，`log.csv` 从源的下一次更新记起。源检查点的读数属于源运行，这里不再评测；设了 `eval.source` 时例外，驱动先在本次运行的模拟器上评测源检查点，写进 `evals/uNNNNN/`，之后才开始训练。
- 提前停止：从第 `from` 次更新起，每次例行评测都与 `lag` 次更新之前那次例行评测逐局配对。同一批开局上，当前胜局数减去 `lag` 次更新前的胜局数不大于 0，即配对差的点估计不大于 0，就算一次没有变好；区间不参与判定。连续 `patience` 次没有变好时，驱动在这次评测后正常结束，退出码 0，与到达目标时相同。`segments.jsonl` 的终点一行记下原因 `early stop` 和这几次比较。续训重新起步时，驱动按已有的读数重新判定。`from` 与 `lag` 须为 `eval.every` 的整数倍。第一次比较的基准读数（第 `from − lag` 次）必须由本次运行测得：它要么是起点之后的一次例行评测，要么是设了 `eval.source` 的源检查点。控制端在提交时核对这一点。
- 关闭 KL 调节（覆盖项 `target_kl=0`）时，学习率只按排程计算，不再乘 KL 调节因子：从 KL 调节已经动过因子的检查点起步时，驱动把因子复位为 1，并在这一段的起点记下原值（`kl_factor_reset`）。固定学习率的写法是 `lr=<值> lr_floor=<同值> target_kl=0`；每次更新实际用的学习率见 `log.csv` 的 `lr` 列。
- 停下：运行目录里出现 `STOP` 文件，或进程收到 SIGTERM，驱动在当前这次更新后保存并以退出码 143 结束；正在做的开发面板评测也停掉，下次启动补完。到达目标退出码为 0。
- 开发面板评测：保存后以子进程调用 `jimbomind eval`（纯模型贪心，[评测](evaluation.md)），写在 `evals/uNNNNN/`，动作层与训练相同（配置打开 `reorder_mask` 时评测也打开，并做[屏蔽无效重排的抽查](evaluation.md#屏蔽无效重排的抽查)）。完成后逐局记录用 zstd 打包成 `records.jsonl.zst`（读回核对后删掉原文件），读数和耗时记入 `evals.jsonl`。续训时先补做已保存检查点上还没完成的评测（`evals.jsonl` 没有记录，或打包文件不在），只补缺失的局。
- 打开 `disable_softlocks` 的对照读数写在 `evals/uNNNNN-softlocks-on/`，`evals.jsonl` 中这一行的 `variant` 为 `softlocks-on`、`disable_softlocks` 为真；它不是标准读数，不进学习曲线。
- 均化版：网络参数逐项按 float64 求等权平均，存回原精度，格式与训练器的 `model.pt` 相同，写在 `averages/uNNNNN.pt`，只用于评测，续训仍从原检查点。读数写在 `evals/uNNNNN-avg/`，`evals.jsonl` 中这一行的 `variant` 为 `avg`，`weights` 记均化文件的 SHA-256 和所平均的各检查点（更新数与 SHA-256）；它不进学习曲线。

### 本机预检末版续训

`jimbomind.recovery.audit_source(checkpoint, run_json, wheel)` 用 CPU 读取第 20,000 次更新的完整存档。传入同次末版评测的 `run.json` 和当时的模拟器 wheel。先核对存档文件和 wheel 摘要，再按网络张量复算评测权重摘要，核对动作层、计数、优化器、KL 控制器、课程和完成表。均化权重不能用于续训。

`Drill(新目录, 分组表)` 只演练索引分配和镜像恢复，不启动训练或占用实际区间。分组表以 `probe`、`screen`、`validation1` 到 `validation3` 为键，值为 `Group(起点, 分段种子元组, 对照上限, 新法上限)`。一次演练中要相互隔离的组须放在同一张表里。历史三组从 0、10 亿、20 亿起步，保守排除前 30 亿个索引，包括末版游标 1,310,724,096。

- 每臂用 `Limits(最多有效更新数, 各次重启的损耗上限元组, 预算)`。每次更新预留 65,536，每次启动另留 1,024 供重置，再加各次损耗上限。两臂共用较大的预留量、同一起点和对应段种子。各段换种子，各组不复用种子。
- `drill.run(组名, 臂名, mirror=摘要, updates=最多更新数, quote=报价, charge=实耗)` 模拟一段。臂名为 `control` 或 `candidate`。首次传 `SOURCE`，之后传有效存档的 `sha256`。若首次存档前断线，在同一演练中仍传 `SOURCE`，从上一段安全上界继续，不回到 `S`。报价、实耗和预算使用同一整数单位。`completed` 指实际存档次数，默认等于 `updates`。传 `disconnect=True` 模拟断线。只有正常停下且恢复最新存档才从存档游标继续，否则跳过整个不确定尾段。每段取用前先保存上界；控制端须持续在场，丢失记录或控制端回执就停止。
- `drill.report(组名, 臂名)` 给出有效更新 `effective`、累计实耗 `spent` 和作废区间 `void`。`segments` 保留每段实用区间 `used`、存档、回退和费用，区间均左闭右开。作废可能覆盖已实际使用但须重算的部分，不把两者相加。

实际续训前仍须在两臂分别验证训练器的状态恢复、首批重置前的映射、末端排程、连续更新、精确断点和旧镜像回退，并确认上界不可信、区间或预算不足时能在取用前停机。

## 控制端

```bash
python3 -m jimbomind.colab submit <任务> --config <控制端配置>
python3 -m jimbomind.colab run --config <控制端配置>
python3 -m jimbomind.colab status|stop|resume|ledger --config <控制端配置>
```

一件任务：

1. **抢卡。** 按任务的 GPU 型号（不写为 CPU 运行时）分几路错开请求（`lanes`，默认 8 路，每路约 55 秒请求一次）。会话名以 `jimbomind-` 开头。配置 `race` 时，也用列出的控制端账号各开同样多路请求。共用同一 `home` 的控制端在申请前先占用账号（C9）。占用期间，同一队列的多路请求可以并行，其他队列等该账号空闲或改用其他账号。任务保留最先分到的运行时，其余逐台停机并确认。每台都从获卡起计入所属账号、任务和封顶池，即使另一账号鉴权失败也照记。下一件任务要别的型号时先放掉当前运行时。
   请求超时或连接中断后，控制端按请求名查找会话。如果暂时查不到列表，控制端暂停，保留请求名、费用归属和账号占用。先处理故障，对暂停的控制端执行 `resume`，再启动它核对请求、停掉多余运行时并结算。没有获卡的请求不计费；未收到分配时间的会话按请求发出时间估算占用起点。
   列表里没有该会话时，控制端还要核对申请前后的余额。余额相同才清除未决请求。余额变化或缺少读数时，可能有运行时已下线，也可能是其他项目产生了费用。控制端保留占用并暂停，须人工核实费用归属；仅执行 `resume` 会再次核对。其他队列须等核对和结算完成才能接管该账号，接管时重新检查封顶。升级时先停止共用同一 `home` 的所有旧控制端，再统一换版。
2. **准备。** 记下 GPU、驱动、CUDA 和 Colab 镜像标签，与上一个会话不同时在结果里标出（`environment_changed`）；发包、核对哈希、装环境，记下 torch 等版本。
3. **放回。** 运行时上还没有这个运行目录时，把服务器的镜像放回去，`ckpt.pt` 指向镜像里最新的检查点，再用同一条命令起驱动，从那里续训。
4. **运行中。** 每 30 秒查一次进程和显存占用；有新检查点、新段或到同步间隔（默认 10 分钟）就把运行目录拉回服务器镜像，再传到 Drive 的 `runs/<运行名>/`（不传 `ckpt.pt`、`last.pt` 和训练内评测打包前的原始记录；单独评测会同步原始记录，压缩包核验通过后再删除原件），rclone 核对大小和哈希后，逐个核对每个检查点在 Drive 上的 SHA-256 与驱动记录的一致。
5. **留存。** 每次运行保留最近 3 个检查点、全部里程碑、声明的参数点和终点。清理其余检查点之前，到当时为止的里程碑、声明参数点和终点必须都已镜像，并在 Drive 上通过 SHA-256 核对；有一个没核对过，就先不清理。只清理已记进 `checkpoints.jsonl` 的副本。清理从运行时、镜像和 Drive 三处一起删，每次删除连同当时已核对的文件与哈希记入结果。
6. **结束。** 驱动退出后最后同步一次，并重新核对镜像里每个检查点在 Drive 上的 SHA-256（之前核对过的也重查）。没通过就先放掉运行时，再从服务器镜像重传（默认 3 次，间隔 1 分钟），每一轮都重查全部检查点；没有一轮全部通过时，任务记为出错并停下等开发者，不算完成。退出码 0 且核对通过为完成：核对更新数连续（`log.csv` 从首段起步的下一次更新起各出现一次，从头训练即 1..N，分叉续训从源检查点的下一次更新起，且至少到最新的检查点；从源起步的首段和之后每段都从一个已保存检查点的更新数和 `next_seed` 起步），写谱系，接着做下一件或放卡。

会话开到 23 小时时控制端写 `STOP`，驱动保存退出后换一台接着训，不等 Colab 收回。

### 断线与恢复

- 连接断了先在 2 分钟内重连；会话不在了或连不上就算丢失：还挂着的会话照样停掉，不为连不上的运行时付费，并确认 Colab 已不再列出它，确认不了就停下等开发者。确认之后抢一台新的，从镜像续训。
- 从发现丢失到新运行时上驱动起步的时间记为恢复耗时。
- 连续 2 个会话都没有新的检查点（评测任务是没有新的记录）时，控制端停下并在 `status` 里说明原因，等开发者处理后 `resume`。
- 任务可以带一次受控中断（`interrupt.after_update`，评测任务为 `after_records`）：运行到这一点、对应检查点已在 Drive 上核对过时，控制端直接停掉运行时，用来演练上面的恢复。

### 空闲释放

队列空了：策略 `release`（默认）马上放卡；`hold` 留着卡等新任务，空到 `idle_release_minutes`（默认 60）就放。放卡后列会话确认它已不在，确认不了就停下等开发者。

## CU 记账与封顶

- CU 按实际消耗记。两个账号也有其他项目在用，所以每个会话的扣费这样定：整个会话期间账号上没有别的运行时，取申请前与停掉后的余额差；否则取本会话给账号增加的每小时速率（分到之后第一次采样的速率减去申请前一刻的速率）乘以占用时长。之后的采样里运行时数相同、增加的速率却不同（其他项目的运行时在两次采样之间换过），扣费方式标为 `rate (conflicting samples)`。会话进行中按速率乘时长估算；还没测到速率，或申请前没取到账号用量时，按偏高的预设速率估，扣费方式标为 `assumed rate`。
- 会话从分到起就记在申请它的任务名下，准备阶段就失败的会话也照样计入任务、封顶池和项目累计。一个会话上做了几件任务时，按时间分摊：每件从开始到下一件开始，第一件从分到运行时算起，最后一件算到放卡。
- 封顶：`caps.json` 给每个封顶池设上限，任务写明所属的池（`cap_pool`），也可以另设本任务的上限（`cap_cu`，用于调低的测试封顶）。池的花费按两个账号合计。停车余量是 10 分钟（默认）的花费：本会话的速率，加上其他未结算、眼下记在同一池的会话的速率。抢卡前、起任务前和运行中都查一次：花费加余量达到上限时不再申请运行时；运行中则写 `STOP`，驱动保存退出，控制端最后同步一次并交出学习曲线，放卡后停下等开发者。
- 谱系：每次训练记来源检查点、本次步数与 CU、谱系累计和全项目累计（含筛掉的训练）。任务的 `source`（`{"run": <源运行>, "update": <更新数>}`）指向服务器上另一次运行镜像里的检查点：控制端开工前从源运行的 `checkpoints.jsonl` 查出它的 SHA-256（查不到就停下等开发者），记进账本的谱系；新运行还没有自己的检查点镜像时，把它发到运行时作为 `ckpt.pt` 并在运行时上核对哈希。这次运行的步数从源的步数算起，谱系累计含源运行的谱系 CU。探针、演练这类测量用的运行标为 `measurement`，CU 计入项目累计，不进谱系。任务结束时写的谱系用的是估算；放卡定下扣费后，结果里的谱系（含 Drive 上的副本）随之重写并标 `final`，这次运行另有任务在跑时留给那件任务去写。扣费不是实测的（按预设速率，或速率采样冲突）会话，出现在这次运行里时谱系标 `estimated`，出现在全项目里时标 `project_estimated`。
- 账本（`ledger/ledger.json`）、各次会话的余额与速率采样都只存在服务器和私有 Drive 上；公开材料只写 CU 汇总。

### 学习曲线

每次同步后控制端从镜像生成 `curve.csv`，并传到 Drive 的 `reports/<运行名>/`：横轴为环境步数，另列更新数、训练 GPU 小时（驱动各段运行时间之和，含丢失会话里白跑的部分）、墙钟小时（自第一次启动起）、训练胜率，以及做过开发面板例行评测处的全牌组读数和区间。丢失会话在最后一个检查点之后跑的那段更新，续训时被丢掉，不进曲线。

训练胜率都是抽样动作下的胜率。`train_win_mixed` 由驱动在每次更新后从训练器的对局统计算出：最近 2,000 局已结束的训练对局，新开局和起始池局都算。其余几列取自 AnteZero 的 `log.csv`：`train_win` 为最近 2,000 局新开局（不含起始池局，按训练的牌组权重）；`train_win_unweighted` 为每副牌组最近 500 局新开局等权；`train_start_win` 与 `train_start_share` 为最近 2,000 局已结束对局中起始池局的胜率和占比。对局统计不存进检查点，续训后这几列从新段的对局重新累计。

## 服务器上要准备的

- 专用用户，装 uv、rclone、rsync 和 OpenSSH；每个账号一个 colab CLI 包装脚本（把 `HOME` 指向该账号自己的令牌目录）；一把只给 `colab ssh` 用的 ed25519 密钥。
- rclone 的 Drive 远端；凭据只在服务器上，运行时上不放任何凭据，只收到 SSH 公钥。
- 目录 `<home>`：`code/current/src` 为控制端代码（从归档的代码包解出），`config/`、`packages/`（归档取回的文件与清单）、`ledger/`（账本与 `caps.json`）、`controllers/<名字>/`（状态、队列、SSH 日志）、`runs/<运行名>/`（镜像、上传核对记录、结果、日志、学习曲线）。

控制端配置：

```json
{"name": "<名字>", "account": "<账号标签>", "colab": "<colab 包装脚本>", "identity": "<密钥>",
 "home": "<home>", "drive": "<remote>:<路径>", "rclone": "<rclone>", "policy": "release"}
```

可选项：`idle_release_minutes`、`lanes`、`grab_hours`、`session_hours`、`sync_minutes`、`poll_seconds`、`usage_minutes`、`reconnect_seconds`、`stop_timeout_minutes`、`cap_margin_minutes`、`loss_limit`、`rate_guess`、`race`（其他控制端配置文件的路径列表，相对于本配置文件，抢卡时也用这些账号请求）。

训练任务：

```json
{"name": "probe-l4", "kind": "train", "run": "probe-l4", "gpu": "L4",
 "bundle": "code/jimbomind-<提交>.tar.gz", "wheel": "wheels/<分叉短提交>/<wheel 文件名>",
 "measurement": true, "cap_pool": "segment-1", "cap_cu": 5, "probe": {"warmup": 30},
 "train": {"config": "configs/baseline_1024x64.yaml", "overrides": [], "target_updates": 130,
           "eval": {"every": 1000, "at_end": true}}}
```

评测任务把 `train` 换成 `"eval": {"checkpoint": "<归档内路径>", "per_deck": null, "batch": 256}`，可选项：`workers`（`eval --workers`，工作进程数）、`reorder_mask`（打开屏蔽无效重排）、`salt`（十六进制评测盐）、`inference`（推理配置的 JSON 对象，见[推理辅助](inference.md)，提交时核对，控制端把它写到运行时上再以 `--inference` 传给评测）。

`eval.reorder_mask` 默认 `false`。`inference` 里可省略 `reorder_mask`，显式指定时必须与任务一致，否则提交时拒绝。

单独评测中断时，镜像保留 `records.jsonl` 供续跑。完成后，运行时用 zstd 打包并解压核对，控制端核对镜像和 Drive 的压缩包 SHA-256，确认一致后两处仅保留 `records.jsonl.zst`。核验失败时任务留在队列，镜像保留原文件。`results.json` 的 `records` 给出局数和压缩包摘要 `packed_sha256`。要用 `report` 或 `heldout` 核对，先在运行目录的副本中执行 `zstd -d records.jsonl.zst`。

从另一次运行的检查点分叉续训，例如第 8,000 次起固定学习率续 1,000 次并测均化版：

```json
{"name": "cont-fixed", "kind": "train", "run": "cont-fixed", "gpu": "G4", "source": {"run": "base", "update": 8000},
 "bundle": "code/jimbomind-<提交>.tar.gz", "wheel": "wheels/<分叉短提交>/<wheel 文件名>", "cap_pool": "<池>",
 "train": {"config": "configs/baseline_1024x64.yaml", "overrides": ["lr=1e-5", "lr_floor=1e-5", "target_kl=0"],
           "target_updates": 9000, "declared_updates": [8800, 8900, 9000], "average": [8800, 8900, 9000],
           "eval": {"every": 1000, "at_end": true}}}
```

## 探针

带 `probe` 的训练任务结束时，结果里给出：预热之后的端到端吞吐（环境步每秒，以及每次更新的秒数）、采样与学习各占的时间、torch 的显存峰值、`nvidia-smi` 看到的显存占用最大值，以及终点评测的耗时。准备耗时（分到运行时到起训练，分为发包、装环境、放回）、GPU 型号与驱动、所用 C3 和 CU 速率分别在结果的事件、运行说明和账本里。

### 完整末版续训探针

通过 Xterminal 连接甲骨文服务器上的控制端。主账号配置 `"race": ["c.json"]`、`"lanes": 8`，主账号和账号 c 各开 8 路，错开申请 G4。先确认两边没有占用，任一账号获卡后停止其余申请，释放并核对多分到的会话。留用一张卡依次运行两臂，两个账号的实扣合计。

在同一台已获准的 GPU 运行时上，从钉定分叉的 `agent/` 目录执行。需要上面的训练依赖、同版 `antezero_agent`、已安装的准入 wheel 和完整末版对应的评测 `run.json`。由控制端先锁定新索引区间、随机流及每臂可用秒数，另留准备、归档和放卡费用：

```sh
python -m jimbomind.probe --source "$CHECKPOINT" --run "$EVAL_RUN" --wheel "$WHEEL" \
  --out "$NEW_DIR" --start "$FIRST_INDEX" --stream "$FIRST_STREAM" --seconds "$ARM_SECONDS"
```

两臂都从第 20,000 次更新的完整状态恢复，沿用 AnteZero 基线配方、文本嵌入初值表和人类起始池，保持无效重排屏蔽。指数排程继续，KL 步长为零但 EMA 继续更新，起始池抽取概率固定为末端值。对照保留原采样。候选只增加共享读出的线性通关概率头，独立初始化，Adam 跟随同一学习率。跨批缓存判定前的可见输入，过第 8 底注 Boss（含免死）记胜，此前失败记负；忽略无尽和未决截断。每次更新重算已决局，局内取平均、局间等权，以 0.1 倍二元交叉熵参与原有 PPO 步。评测仅用原策略参数，导出时去掉 `clear.` 参数。探针不做选版。

每臂三段各跑 8、2、2 次更新。第一段干净退出，第二段精确恢复后中断进程，第三段从倒数第二份镜像重算，跳过作废尾段。有效新增 11 次，预留 789,504 个索引，三段基础流依次加 100,000。用前写入分段上界，结束后再申请一次，确认拒绝。`plan.json`、两臂分段账、`restored.json`、`updates.jsonl` 和镜像一起核对，按有效记录去重，作废记录仍计费。耗时分列训练和含存档时间，缓存字节数为可见输入净量。控制端须另核实整场墙钟、费率与实扣。中断范围是训练进程，控制端和镜像目录须存活；意外失联或记录不全时暂停，不能重用原区间。

## 转回本机训练

只能由开发者宣布。同一条驱动命令可在本机运行，先降配重测吞吐：覆盖项加 `microbatch_size=512 buf_device=cpu`。本机结果不与 Colab 结果配对；跑到一半的组在 Colab 恢复后补完，或整组在本机重跑。
