# 正式评测与演练

本机负责两阶段检查、消费登记、配对、场地选择、判定和复核材料。Colab 负责隐藏信息不变性检验、解码往返检验，以及选中模拟器场地时的整批推理。两边安装[同一份代码与 wheel](install.md)，用同一检查点、CUDA 和推理配置。本机另需 Windows 原版桥和[终局夹具证据](heldout.md)。Colab 使用带 `train` 依赖的运行环境。只在已分配、队列空闲的 GPU 上运行一个任务。命令不申请、释放机器或对外发布。

正式评测的配对两侧、两项检查和整批推理统一使用 FP32（`autocast=none`、`tf32=false`）。生成承诺前须用相同实现和精度重新取得开发面板记录。FP32 可减少跨设备的舍入差异，但不保证逐位复现。

## 两种起点

- **演练**：本机 `python -m jimbomind.formal rehearse TRIAL --checkpoint MODEL.pt [--reorder-mask]`。TRIAL 必须是新的私有目录。命令输出一次性检查盐。取开发面板每副前两局，使用纯模型、开发动作上限与模拟发布记录。模拟批与正式存放目录格式不同；演练结果只证明流程，不能授权正式评测。
- **正式**：先独立确认开发面板触发条件和历史资格，再按[留出批](heldout.md)生成、承诺、经批准发布并登记。用 `heldout status` 给出的 `check_salt`。纯模型已是主成绩时，同一角色的两条声明在 `heldout new` 里给相同的开发运行。带辅助时要同时冻结同一网络关闭全部辅助的纯模型，登记相应声明；比较上一版时同时冻结上一版。
  纯模型已有正式结果时，只冻结同批测量用的纯模型，不重复登记其声明。

## 第一阶段

在 Colab 上对每个不同的冻结智能体运行（有辅助时追加 `--inference CONFIG`；使用屏蔽时追加 `--reorder-mask`）：

```bash
python -m jimbomind.formal_worker checks --checkpoint MODEL.pt --sim-wheel WHEEL --salt CHECK_SALT --out CHECKS
```

检验从开发面板每副取 20 点，每点重抽 4 次。将 `CHECKS/` 的两份结果传回本机私有目录。保留查验盐、设备型号和版本，不传游戏文件。创建私有 `plan.json`，路径按命令的工作目录解析：

```json
{
  "wheel": "sim.whl", "bridge": "jimbomind-parity.exe",
  "lua51": "<Windows DLL path>", "scripts": "<Windows scripts directory>",
  "fixtures_run": "fixtures-run", "manual_confirmation": "manual.json",
  "admission_run": "admission-run", "parallel": 8, "candidates": 1,
  "players": {"evaluated": {"checkpoint": "MODEL.pt", "checks": "CHECKS"}},
  "own_gains": [], "privileged_training_signal": false
}
```

`candidates` 填筛选过的候选总数；自研增益与外部起点分列。每个角色给单个检查点文件；带辅助的角色另给 `inference` 文件。不同的纯模型和上一版分别用 `pure_model` 和 `previous`。作废后新批重测用 `fix_evidence` 列出修复证据文件。

比较上一版时，`players.previous` 的检查点、推理配置和检查结果都要对应冻结的上一版。若实现不同，在该角色下加 `"agent_bundle": "PREVIOUS_DIR"`，指向已解包的代码归档（`python -m jimbomind.colab bundle` 的输出）根目录（含 `jimbomind/src/` 和 `agent/src/`）。在 Colab 对该角色执行 `checks` 和 `simulate` 时都加 `--agent-bundle PREVIOUS_DIR`，使用同一归档在运行时上的路径。省略时沿用当前安装的实现。

归档是可执行代码，只用自行审查过并按保存的摘要核对过的副本；本机计划和工作者参数由操作者提供。旧实现须兼容当前环境、智能体协议和正式推理设置。往返检验在框架内执行，归档的 `skeleton.py`、`visible.py` 必须和框架逐字节相同，否则拒绝使用。归档路径不写入整批请求。

`checks` 记录实际运行的智能体身份，由本机在第一阶段核对。运行计划的输入检查和整批推理启动时均核对完整冻结身份，包括两部分代码指纹；不匹配时停止，不能替换冻结身份。

```bash
python -m jimbomind.formal run plan.json --rehearsal TRIAL
# 正式改为：
python -m jimbomind.formal run plan.json --store STORE --batch N
```

同一存放目录只安排一个写入者。第一阶段通过后即登记消耗，随后才把开局交给评测。中断后在原目录原参数续跑。工作目录为批次的 `evaluation/`（演练在 `TRIAL/trial/`）。

## 把关与第二阶段

取已承诺随机流每副前 `per_deck` 局（正式默认 40，允许 20–40），保留原序号。两侧在本机逐决策推理。未完成超过 5% 时作废。按原版逐局墙钟总和（含推理和重放）除以同时运行的槽数估算满载机时，按样本量外推全批。≤24 小时就在原版测，沿用已打过的原版记录；否则在模拟器测，准入对拍、第一阶段检查、把关与实际运行的分叉提交和 wheel SHA-256 必须一致，且没有未解决的实质偏差。翻转和未解释的规则偏差按实质偏差处理。整批出现接口偏差时先修复再继续，不作为有效胜负登记。

原版场地出现接口偏差（包括配对查出的编码差异）时，先查明并修复，在计划里用 `interface_fix` 指向修复证据文件后续跑。原桥只重打受影响的局，旧记录留在 `repairs/`。若桥已换版，须先重做真实客户端冒烟、更新终局夹具证据；旧原版记录全部失效，重新打原版侧并按新速度定场地。模拟器版本、智能体、盐和开局不变。

更换桥时，`smoke_run` 填新桥的真实客户端冒烟目录（含 `meta.json` 和 `client-report.json`）。若报告仅因已确认的模组差异未通过，须先逐项复核，再用 `smoke_acceptance` 对象给出 `report_sha256` 和 `explanation`（差异归因与验收依据）。游戏文件和模拟器身份不得随桥一起更换。

选中模拟器且第二阶段通过后，本机命令以 2 退出。仅将 `evaluation/simulation.json`、`openings.json` 和所需的私有输入带到 Colab。每个请求角色依次执行，带辅助时追加同一配置：

```bash
python -m jimbomind.formal_worker simulate --request simulation.json --manifest openings.json \
  --role evaluated --checkpoint MODEL.pt --sim-wheel WHEEL --out RUN
```

中断时保留原始记录并续跑。完成后传回 `run.json`、已读回校验的 `records.jsonl.zst` 到本机 `evaluation/simulator/<角色>/`，重跑本机 `run`。其他失败不放行整批，查阅 `preflight/` 和 `evaluation/gate.json`。

## 判定与复核

只有完整分母才能判定。主成绩与纯模型分别以 95% 下界严格高于 35.3% 为准；50% 要求下界至少 50%；与上一版比较要求同批配对差下界严格为正。区间只表示开局抽样误差。

`evaluation/review/` 内含承诺、盐和清单、权重、身份、检查结果、配对和逐局记录、清单与历史。`results.json` 给出分牌组和总体区间、声明判定与措辞。用 `python -m jimbomind.formal verify DIR` 核对文件摘要、身份和记录并重算结果。`index.json` 的摘要须另行保存核对；同目录索引只检查完整性，不证明来源。复核成功后正式结果按声明分别登记。揭示和降为开发面板仍按[留出批流程](heldout.md)操作。复核包在批准前保持私有，公开任何材料前单独审阅路径、披露范围与许可。

新复核包（`formal-review-v2`）的 `results.json` 另列 `timing`。`by_role` 下各独立运行按逐局记录的设备型号分组。模拟器整批评测必须记录 GPU；原版场地还允许 `cpu`，未标明设备时归入 `unknown`。角色共用同一运行时只用 `same_run_as` 指向实际运行的角色，不重复累计。

每组的 `inference_seconds` 是记录留存的单次尝试中，计时原语内的 `primitive_seconds` 与原语外的 `outside_seconds` 之和。`recorded_attempts` 包括以故障记负的尝试；`replays_without_inference_timing` 另计此前因环境故障而重放、没有保存推理总秒数的尝试。不估算缺失的时间，也不计独立的把关样本或已被替换的记录；沿用到正式整批的原版把关局只计一次。`wall_seconds` 单列逐局墙钟的和，含推理、环境和已记入墙钟的重放，并非纯环境耗时或机器实际用时。

复核会用逐局记录重算这些汇总。已有 `formal-review-v1` 复核包仍按原格式验证。
