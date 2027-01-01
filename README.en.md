<div align="center">

# JimboMind

**A Balatro Gold Stake agent trained from scratch, and the tools to evaluate agents like it**

[![Release](https://img.shields.io/badge/release-v2-blue?style=flat-square)](https://github.com/qiyi71w/JimboMind/releases/tag/v2)
![Balatro](https://img.shields.io/badge/Balatro-1.0.1o-d95652?style=flat-square)
![Python](https://img.shields.io/badge/Python-%E2%89%A53.12-3c873a?style=flat-square)
[![License](https://img.shields.io/badge/license-MIT-yellow?style=flat-square)](LICENSE)

[简体中文](README.md) | English

[Results](#results) • [Quick start](#quick-start) • [How it works](#how-it-works) • [Evaluation harness](#evaluation-harness) • [Documentation](#documentation)

</div>

The agent plays whole Balatro runs on Gold Stake with a single network and one set of weights for all 15 starting decks. It was trained without human games and without anyone else's weights. The repository also has an evaluation harness, which measures how often an agent wins when it can use only what a player can see.

## Results

Gold Stake win rate of agent v2 in the simulator, as the average of the 15 decks' win rates:

| Mode | Games | Win rate | 95% lower bound | Weakest deck (Black) |
| --- | ---: | ---: | ---: | ---: |
| Plain | 45,000 | **86.28%** | 85.98% | 58.2% |
| Thinking ahead when unsure (engine as released with v2) | 4,590 | **88.28%** | 87.37% | 61.8% |

Both rows use the same weights, but different versions of the engine and different openings, so they cannot be subtracted from each other. The plain row was measured with the current engine. The other was measured with the engine released with v2 and has not been measured again with the current one.

<details>
<summary>Win rate of each deck</summary>

| Deck | Blue | Yellow | Magic | Ghost | Zodiac | Red | Anaglyph | Checkered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 95.7% | 94.7% | 92.5% | 91.9% | 91.1% | 89.5% | 87.8% | 87.7% |
| Thinking | 96.1% | 96.4% | 91.8% | 93.1% | 93.1% | 95.1% | 90.8% | 90.2% |

| Deck | Green | Abandoned | Painted | Erratic | Plasma | Nebula | Black |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 87.3% | 86.6% | 85.8% | 83.8% | 82.9% | 78.8% | 58.2% |
| Thinking | 86.6% | 88.2% | 87.3% | 89.5% | 82.4% | 81.7% | 61.8% |

3,000 games per deck in plain mode, 306 per deck when thinking ahead.

</details>

Each row has a seed range of its own, and neither was used for training or for choosing a version. On the 45,000 plain games the engine released with v2 wins and loses exactly the same games as the current one. On the 4,590 openings played with thinking ahead, that engine wins 86.19% in plain mode. On 14,400 other openings, with both in plain mode, v2 wins 10.5 percentage points more than v1.

There were two further checks. In the first, things the player cannot see, such as the order of the deck, were changed to find out whether the agent's choice changed with them. In plain mode it never did in 847,152 changes. When thinking ahead, the current engine's choice never did in 63,505 changes either; with the engine released with v2 it did in 10 of 63,221, and the [record of checks](docs/agent.md#成绩) gives the cause. In the second, the 73,724 commands of 150 games were replayed in the original Lua scripts, and the state after every step and the outcome of every game matched the simulator.

> [!NOTE]
> These numbers come from the agent's own exam program. It has not been through this repository's [formal evaluation](docs/formal.md) and has not played in the game client. The engine picks candidate plays for the network, and thinking ahead calls the network many times. The [glossary](GLOSSARY.md) counts both as inference aids, so neither row is a pure-model win rate.

## Quick start

You need Linux, an NVIDIA GPU with CUDA, [uv](https://docs.astral.sh/uv/), stable Rust and a C compiler such as gcc.

```bash
git clone --branch v2 https://github.com/qiyi71w/JimboMind.git
cd JimboMind
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[agent]" ./native
curl -LO https://github.com/qiyi71w/JimboMind/releases/download/v2/jimbomind-v2.pt

# 10 games per deck, 150 in all
.venv/bin/python -m jimbomind.own.exam jimbomind-v2.pt --first 7900000000000 --games 150
```

The last command prints one line of JSON with the overall win rate and the wins of each deck. On an RTX 5070 Ti laptop it takes about 16 seconds and wins 128 games; on another GPU a few games may end differently.

> [!TIP]
> Add `--think 8,8,8` to have the agent think ahead when it is unsure. It wins more often but is much slower. To train further from these weights, see [training](docs/agent.md#训练).

## How it works

At each decision, an engine written in Rust computes the exact score of each hand, picks the plays worth considering out of hundreds or thousands, and states the consequences it can work out in advance. A transformer with 7.75 million parameters then reads the table and these candidates, scores each action and estimates the chance of winning the run. Blinds, the shop, packs, plays and discards are all chosen from the candidates.

With `--think`, when the agent is unsure of a decision, it first deals the hidden cards again several times on copies of the run, plays each action on for a while, and picks the one with the best average result.

The network started from random parameters and played 38.85 million games. The game rules are run by the simulator of [AnteZero](https://github.com/namecallfilter/antezero) (MIT license, copyright of its authors), in [this project's fork](https://github.com/qiyi71w/antezero). For the method and the known limits, see [the agent's page](docs/agent.md).

## Evaluation harness

The harness currently evaluates checkpoints in AnteZero's format. The agent above is not connected to it yet. The harness can:

- run the agent in its own process, give it only the [visible state](docs/visible-state.md), the network observation and the legal actions at each decision, and test with a [hidden-information invariance check](docs/evaluation.md#隐藏信息不变性检验) whether it uses anything else;
- have an independent judge decide from the game's trajectory whether the run was won, and report win rates with intervals for each deck and overall, or compare two checkpoints game by game;
- charge [inference aids](docs/inference.md) such as lookahead and joker ordering for their computation, stop them when the budget runs out, and switch each one on or off;
- [compare the simulator step by step](docs/parity.md) with the original game running headless, or let an agent play directly on the original;
- manage the [held-out batches](docs/heldout.md) for formal evaluation: each is publicly committed to before it is used, used once, and then added to the development panel.

Build the simulator wheel and set up the environment as described in [installation](docs/install.md), then:

```bash
# the first 10 openings per deck of the development panel, 150 in all
.venv/bin/jimbomind eval --checkpoint <checkpoint> --sim-wheel <antezero_sim wheel> \
  --out evals/first --per-deck 10
.venv/bin/jimbomind report evals/first
```

## Documentation

The documentation is in Chinese.

| Topic | Page |
| --- | --- |
| The agent's results, weights, training and limits | [JimboMind agent](docs/agent.md) |
| The CPU-only package: messages, what it supports, building it | [Local service](docs/service.md) |
| Installing and updating | [Installation](docs/install.md) |
| Evaluation, statistics and all commands | [Evaluation](docs/evaluation.md) |
| The fields an agent can see | [Visible state](docs/visible-state.md) |
| Lookahead, joker ordering and the compute budget | [Inference aids](docs/inference.md) |
| Requirements and steps of a formal evaluation | [Held-out batches](docs/heldout.md), [Formal evaluation](docs/formal.md) |
| Comparison with the original game | [Parity](docs/parity.md) |
| How the code is organized, how to run the tests | [Architecture](docs/architecture.md), [Development](docs/development.md) |
| What the terms mean exactly | [Glossary](GLOSSARY.md) |
