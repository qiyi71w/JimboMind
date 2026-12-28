# JimboMind

JimboMind 衡量智能体在 Balatro 1.0.1o 金注难度下、只用玩家可见信息打通全部 15 副起始牌组的能力。

## 状态

开发中。现有部分是模拟器上的评测：对 AnteZero `4475dad` 格式的检查点，在开发面板上用纯模型贪心或带推理辅助的智能体对局，由独立判定器从轨迹判定金注通关，逐开局落盘，并给出各牌组与全牌组金注胜率及区间、两个检查点的逐局配对差。智能体每个决策收到可见局面、网络观测和合法动作；单局计算预算按计数原语记账并强制执行；推理辅助（回合内确定化前瞻、小丑排序求解器、三种预算分配）在预算内运行，可逐项开关；隐藏信息不变性检验可以对任一智能体运行；正式评测用的留出批有生成、承诺与核对、一次机会登记和两阶段消耗前检查。另有在本机 Windows 上与无界面原版逐步对拍的准入工具，它同时检验封装层观测的隐藏信息，并统计封装层诊断；同一工具也作为原版评测桥，让冻结的智能体在无界面原版上对局，再与它在模拟器上的同一批开局逐局配对，给出未完成比较的比例、模拟器偏差的上界和原版胜率。训练在 Colab 运行时上进行：服务器上的控制端从归档安装环境、按时把检查点镜像到 Google Drive 并核对哈希、断线后从镜像续训、按实际 CU 记账并在封顶处停车。

仓库里还有一个从零训练的智能体：一张网络打完整局，15 副牌组用同一份权重，没有用人类对局，也没有用外部的权重。成绩、权重和用法见[自研智能体](docs/own-agent.md)。

## 快速上手

需要 Linux、Python ≥ 3.12，以及本地构建的模拟器 wheel（本项目的 AnteZero 分叉，构建见[安装与更新](docs/install.md)）。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python <antezero_sim wheel> --no-deps \
  "antezero-agent @ git+https://github.com/qiyi71w/antezero@87d4e9eba272127c11b2db6f1b9263d88450d36d#subdirectory=agent"
uv pip install --python .venv/bin/python -e ".[agent]"

# 开发面板每副前 10 局（共 150 局），纯模型贪心
.venv/bin/jimbomind eval --checkpoint runs/100/ckpt.pt --sim-wheel <antezero_sim wheel> \
  --out evals/u1000 --per-deck 10
.venv/bin/jimbomind report evals/u1000
```

## 文档

- [自研智能体](docs/own-agent.md)：成绩和怎么考的、权重、考试与训练命令、做法、限制。
- [评测](docs/evaluation.md)：开局与开发面板、独立判定器、进程隔离、计数原语与单局计算预算、隐藏信息不变性检验、解码往返检验、故障处理、逐开局记录与续跑、末手漏过关诊断、统计口径、原版评测与逐局配对和命令。
- [可见局面](docs/visible-state.md)：交给智能体的可见局面字段，与「玩家可见信息」的逐项对照；搜索用骨架局面的解码与补齐。
- [推理辅助](docs/inference.md)：推理配置、回合内确定化前瞻、小丑排序求解器、计费、三种预算分配、每局的历史与随机数。
- [留出批与正式评测前提](docs/heldout.md)：留出批的生成、承诺与揭示核对，一次机会登记，两阶段消耗前检查。
- [正式评测与演练](docs/formal.md)：逐局把关、按实测速度选择场地、判定声明、生成和核对复核材料。
- [原版对拍](docs/parity.md)：模拟器与无界面原版的准入对拍、封装层观测的隐藏信息检验、封装层诊断、原版评测桥。
- [安装与更新](docs/install.md)：构建模拟器 wheel、安装、换版本，装自研智能体，构建原版对拍工具。
- [Colab 训练与运行器](docs/colab.md)：训练驱动的检查点与会话内评测、服务器控制端、归档与镜像、断线恢复、CU 记账、封顶与谱系。
- [开发](docs/development.md)：测试。
- [架构](docs/architecture.md)：模块划分与进程边界。
- [术语表](GLOSSARY.md)。

## 许可

[MIT](LICENSE)，包括自研智能体的权重。评测使用的 AnteZero 和自研智能体使用的 AnteZero 模拟器同为 MIT 许可，版权归其作者。
