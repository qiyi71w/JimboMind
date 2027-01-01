<div align="center">

# JimboMind

**从零训练的 Balatro 金注智能体，以及衡量这类智能体的评测工具**

[![Release](https://img.shields.io/badge/release-v2-blue?style=flat-square)](https://github.com/qiyi71w/JimboMind/releases/tag/v2)
![Balatro](https://img.shields.io/badge/Balatro-1.0.1o-d95652?style=flat-square)
![Python](https://img.shields.io/badge/Python-%E2%89%A53.12-3c873a?style=flat-square)
[![License](https://img.shields.io/badge/license-MIT-yellow?style=flat-square)](LICENSE)

简体中文 | [English](README.en.md)

[成果](#成果) • [快速上手](#快速上手) • [工作原理](#工作原理) • [评测框架](#评测框架) • [文档](#文档)

</div>

JimboMind 包含一个从零训练的 Balatro 金注智能体和一套评测框架。智能体以单一网络完成整局决策，15 副起始牌组共用同一份权重，训练未使用人类对局或外部权重。评测框架用于测量智能体仅凭玩家可见信息所能达到的胜率。

## 成果

智能体 v2 在模拟器上的全牌组金注胜率（15 副牌组各自胜率的平均）：

| 用法 | 局数 | 胜率 | 95% 下界 | 最弱的黑色牌组 |
| --- | ---: | ---: | ---: | ---: |
| 不推演 | 45,000 | **86.28%** | 85.98% | 58.2% |
| 启用推演（v2 发布时的引擎） | 4,590 | **88.28%** | 87.37% | 61.8% |

两项成绩的权重相同，但引擎版本和开局不同，不能直接相减。不推演的成绩用当前引擎测得；启用推演的成绩用 v2 发布时的引擎测得，尚未用当前引擎重测。

<details>
<summary>15 副牌组各自的胜率</summary>

| 牌组 | 蓝色 | 黄色 | 魔法 | 幽灵 | 黄道 | 红色 | 浮雕 | 方格 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 不推演 | 95.7% | 94.7% | 92.5% | 91.9% | 91.1% | 89.5% | 87.8% | 87.7% |
| 推演 | 96.1% | 96.4% | 91.8% | 93.1% | 93.1% | 95.1% | 90.8% | 90.2% |

| 牌组 | 绿色 | 废弃 | 彩绘 | 古怪 | 等离子 | 星云 | 黑色 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 不推演 | 87.3% | 86.6% | 85.8% | 83.8% | 82.9% | 78.8% | 58.2% |
| 推演 | 86.6% | 88.2% | 87.3% | 89.5% | 82.4% | 81.7% | 61.8% |

每副牌组的局数：不推演 3,000 局，启用推演 306 局。

</details>

两项测试的开局取自各自独立的种子区间，均未用于训练或模型选择。v2 发布时的引擎在不推演的这 45,000 局上，每局的胜负都与当前引擎相同；在启用推演的 4,590 个开局上，它不推演的胜率为 86.19%。在另外 14,400 局相同的开局上，均不推演时，v2 比 v1 高 10.5 个百分点。

此外进行了两项验证。第一项检查智能体是否依赖隐藏信息：保持玩家可见信息不变，改动牌堆顺序等隐藏信息，观察其选择是否改变。不推演时，847,152 次改动均未影响选择；启用推演时，当前引擎的 63,505 次改动也均未影响选择；v2 发布时的引擎在 63,221 次改动中有 10 次选择变化，原因见[测试说明](docs/agent.md#成绩)。第二项检查模拟器与原版是否一致：将 150 局共 73,724 条命令在原版 Lua 脚本中逐条重放，每一步的局面和最终胜负均与模拟器相同。

> [!NOTE]
> 以上成绩由智能体自带的测试程序得出，未经过本仓库的[正式评测](docs/formal.md)，也未在游戏客户端中验证。候选打法由引擎筛选，推演需要多次调用网络；按[术语表](GLOSSARY.md)的定义，两者均属推理辅助，因此两项成绩都不是纯模型胜率。

## 快速上手

需要 Linux、支持 CUDA 的 NVIDIA 显卡、[uv](https://docs.astral.sh/uv/)、Rust stable 和 C 编译器（如 gcc）。

```bash
git clone --branch v2 https://github.com/qiyi71w/JimboMind.git
cd JimboMind
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[agent]" ./native
curl -LO https://github.com/qiyi71w/JimboMind/releases/download/v2/jimbomind-v2.pt

# 每副牌组 10 局，共 150 局
.venv/bin/python -m jimbomind.own.exam jimbomind-v2.pt --first 7900000000000 --games 150
```

最后一条命令输出一行 JSON，包含总胜率和各牌组的胜场。在 RTX 5070 Ti 笔记本上约需 16 秒，结果为 128 胜；使用其他显卡时，个别对局的胜负可能不同。

> [!TIP]
> 添加 `--think 8,8,8` 可启用推演，胜率更高，但速度明显下降。基于该权重继续训练的方法见[训练](docs/agent.md#训练)。

## 工作原理

在每个决策点，Rust 引擎精确计算每手牌的得分，从成百上千种打法中筛选候选，并给出可预先确定的结果。随后，一个 775 万参数的 transformer 根据当前局面为各候选动作评分，并估计通关概率。盲注选择、商店、补充包、出牌和弃牌均从候选动作中选择。

启用推演后，对于把握不足的决策，智能体会在对局副本上多次重新抽取隐藏信息，将各候选动作继续模拟一段，再选择平均结果最好的动作。

网络从随机初始化开始训练，累计 3,885 万局。游戏规则由 [AnteZero](https://github.com/namecallfilter/antezero) 的模拟器实现（MIT 许可，版权归其作者），本项目使用其[分叉](https://github.com/qiyi71w/antezero)。实现细节与已知限制见[智能体文档](docs/agent.md)。

## 评测框架

评测框架目前支持 AnteZero 格式的检查点，尚未接入上述智能体。主要功能如下：

- 在独立进程中运行智能体，每个决策仅提供[可见局面](docs/visible-state.md)、网络观测和合法动作，并通过[隐藏信息不变性检验](docs/evaluation.md#隐藏信息不变性检验)检查其是否使用了其他信息；
- 由独立判定器根据对局轨迹判定是否通关，统计各牌组和全牌组的胜率与区间，并支持逐局比较两个检查点；
- 对前瞻、小丑排序等[推理辅助](docs/inference.md)按计算量计费，预算用尽后停用，各项可单独开关；
- 将模拟器与无界面的原版[逐步对拍](docs/parity.md)，也支持智能体直接在原版上对局；
- 管理正式评测使用的[留出批](docs/heldout.md)：使用前公开承诺，每批仅使用一次，之后降为开发面板。

按[安装与更新](docs/install.md)构建模拟器 wheel 并配置环境后，运行：

```bash
# 开发面板每副前 10 局，共 150 局
.venv/bin/jimbomind eval --checkpoint <检查点> --sim-wheel <antezero_sim wheel> \
  --out evals/first --per-deck 10
.venv/bin/jimbomind report evals/first
```

## 文档

| 内容 | 文档 |
| --- | --- |
| 智能体的成绩、权重、训练和限制 | [JimboMind 智能体](docs/agent.md) |
| 只用 CPU 的推理包：消息、支持范围与构建 | [本地推理服务](docs/service.md) |
| 安装与版本更新 | [安装与更新](docs/install.md) |
| 评测方法、统计口径与命令 | [评测](docs/evaluation.md) |
| 智能体可见的字段 | [可见局面](docs/visible-state.md) |
| 前瞻、小丑排序与计算预算 | [推理辅助](docs/inference.md) |
| 正式评测的前提与流程 | [留出批](docs/heldout.md)、[正式评测与演练](docs/formal.md) |
| 与原版游戏的一致性 | [原版对拍](docs/parity.md) |
| 代码结构与测试 | [架构](docs/architecture.md)、[开发](docs/development.md) |
| 术语定义 | [术语表](GLOSSARY.md) |
