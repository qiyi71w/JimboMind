<div align="center">

# JimboMind

**从零训练的 Balatro 金注智能体，以及衡量这类智能体的评测工具**

[![Release](https://img.shields.io/badge/release-own--agent--v1-blue?style=flat-square)](https://github.com/qiyi71w/JimboMind/releases/tag/own-agent-v1)
![Balatro](https://img.shields.io/badge/Balatro-1.0.1o-d95652?style=flat-square)
![Python](https://img.shields.io/badge/Python-%E2%89%A53.12-3c873a?style=flat-square)
[![License](https://img.shields.io/badge/license-MIT-yellow?style=flat-square)](LICENSE)

简体中文 | [English](README.en.md)

[成果](#成果) • [快速上手](#快速上手) • [它怎么打牌](#它怎么打牌) • [评测框架](#评测框架) • [文档](#文档)

</div>

这里的智能体用一张网络打完 Balatro 的整局金注，15 副起始牌组共用同一份权重，训练时没有用人类对局，也没有用外部的权重。仓库里还有一套评测框架，用来检验智能体只靠玩家看得见的信息能赢多少局。

## 成果

自研智能体 v1 在模拟器上的全牌组金注胜率（15 副牌组各自胜率的平均）：

| 用法 | 局数 | 胜率 | 95% 下界 | 最弱的黑色牌组 |
| --- | ---: | ---: | ---: | ---: |
| 不推演 | 45,000 | **75.57%** | 75.19% | 44.1% |
| 拿不准时先推演再选 | 4,590 | **81.22%** | 80.12% | 50.7% |

<details>
<summary>15 副牌组各自的胜率</summary>

| 牌组 | 蓝色 | 黄色 | 幽灵 | 魔法 | 黄道 | 红色 | 方格 | 绿色 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 不推演 | 88.9% | 88.5% | 83.0% | 82.9% | 81.7% | 79.8% | 76.7% | 75.5% |
| 推演 | 89.2% | 93.1% | 89.2% | 87.6% | 84.6% | 85.3% | 83.3% | 86.3% |

| 牌组 | 废弃 | 浮雕 | 古怪 | 彩绘 | 星云 | 等离子 | 黑色 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 不推演 | 75.0% | 74.7% | 74.2% | 73.1% | 68.3% | 67.2% | 44.1% |
| 推演 | 81.7% | 81.4% | 80.1% | 80.4% | 73.2% | 72.2% | 50.7% |

不推演每副 3,000 局，推演每副 306 局。

</details>

考试用的种子段没有参与训练，也没有用来挑版本。推演只考了其中前 4,590 局，同样这些开局不推演是 76.25%。

另外做了两项核对。一项是改动牌堆顺序这类玩家看不见的东西，看它的选择会不会变：不推演时改了 788,480 次，选择都没变；推演时改了 61,443 次，变了 6 次，原因和对照写在[核对记录](docs/own-agent.md#成绩)里。另一项是把 150 局的 61,840 条命令放进原版 Lua 脚本重放，每一步的局面和最后的胜负都和模拟器相同。

> [!NOTE]
> 这些成绩是用智能体自带的考试程序测的，没有走本仓库的[正式评测](docs/formal.md)，也没有在游戏客户端里打过。引擎会替网络挑打法，推演要多次调用网络，[术语表](GLOSSARY.md)把这两样都算作推理辅助，所以两行都不是纯模型胜率。

## 快速上手

需要 Linux、支持 CUDA 的 NVIDIA 显卡、[uv](https://docs.astral.sh/uv/)、Rust stable 和 C 编译器（如 gcc）。

```bash
git clone --branch own-agent-v1 https://github.com/qiyi71w/JimboMind.git
cd JimboMind
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[agent]" ./native
curl -LO https://github.com/qiyi71w/JimboMind/releases/download/own-agent-v1/own-agent-v1.pt

# 每副牌组 10 局，共 150 局
.venv/bin/python -m jimbomind.own.exam own-agent-v1.pt --first 7700000000010 --games 150
```

最后一条命令输出一行 JSON，里面有总胜率和每副牌组的胜场。RTX 5070 Ti 笔记本上约 18 秒打完，赢 112 局；换一张显卡，个别局的胜负会不同。

> [!TIP]
> 加上 `--think 8,8,8` 就在拿不准时先推演再选，胜率更高，但慢得多。想接着这份权重训练，见[训练](docs/own-agent.md#训练)。

## 它怎么打牌

每到一个决策，Rust 写的引擎先精确算出每手牌的得分，从成百上千种打法里挑出值得考虑的，并写明能预先算出的后果。然后由一个 756 万参数的 transformer 读桌面和这些候选，给每个动作打分，同时估计通关的概率。选盲、商店、卡包、出牌和弃牌都从候选里选。

加上 `--think` 以后，遇到拿不准的决策，它会先在对局的副本上把看不见的牌重新发几遍，让各个动作往下打一段，再选平均结果最好的。

网络从随机参数开始，一共打了 2,713 万局。游戏规则由 [AnteZero](https://github.com/namecallfilter/antezero) 的模拟器执行（MIT 许可，版权归其作者），这里用的是[本项目的分叉](https://github.com/qiyi71w/antezero)。做法和已知限制见[自研智能体](docs/own-agent.md)。

## 评测框架

框架目前评测 AnteZero 格式的检查点，还没有接上自研智能体。它可以：

- 把智能体放在单独的进程里，每个决策只给它[可见局面](docs/visible-state.md)、网络观测和合法动作，并用[隐藏信息不变性检验](docs/evaluation.md#隐藏信息不变性检验)查它有没有用到别的信息；
- 用独立的判定器从对局轨迹判定是否通关，统计各牌组和全牌组的胜率与区间，或逐局比较两个检查点；
- 给前瞻、小丑排序这些[推理辅助](docs/inference.md)按计算量记账，预算用完就停，每一项都能单独开关；
- 把模拟器和无界面的原版[逐步对拍](docs/parity.md)，或让智能体直接在原版上对局；
- 管理正式评测用的[留出批](docs/heldout.md)：先公开承诺再开考，每批只用一次，之后降为开发面板。

先按[安装与更新](docs/install.md)构建模拟器 wheel 并装好环境，然后：

```bash
# 开发面板每副前 10 局，共 150 局
.venv/bin/jimbomind eval --checkpoint <检查点> --sim-wheel <antezero_sim wheel> \
  --out evals/first --per-deck 10
.venv/bin/jimbomind report evals/first
```

## 文档

| 想了解 | 看这里 |
| --- | --- |
| 自研智能体的成绩、权重、训练和限制 | [自研智能体](docs/own-agent.md) |
| 安装、换版本 | [安装与更新](docs/install.md) |
| 怎么评测、怎么统计，全部命令 | [评测](docs/evaluation.md) |
| 智能体能看到哪些字段 | [可见局面](docs/visible-state.md) |
| 前瞻、小丑排序和计算预算 | [推理辅助](docs/inference.md) |
| 正式评测的前提和流程 | [留出批](docs/heldout.md)、[正式评测与演练](docs/formal.md) |
| 和原版游戏对照 | [原版对拍](docs/parity.md) |
| 在 Colab 上训练检查点 | [Colab 训练与运行器](docs/colab.md) |
| 代码怎么分工，怎么跑测试 | [架构](docs/architecture.md)、[开发](docs/development.md) |
| 术语的准确含义 | [术语表](GLOSSARY.md) |
