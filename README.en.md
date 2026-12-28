<div align="center">

# JimboMind

**A Balatro Gold Stake agent trained from scratch, and the tools to evaluate agents like it**

[![Release](https://img.shields.io/badge/release-own--agent--v1-blue?style=flat-square)](https://github.com/qiyi71w/JimboMind/releases/tag/own-agent-v1)
![Balatro](https://img.shields.io/badge/Balatro-1.0.1o-d95652?style=flat-square)
![Python](https://img.shields.io/badge/Python-%E2%89%A53.12-3c873a?style=flat-square)
[![License](https://img.shields.io/badge/license-MIT-yellow?style=flat-square)](LICENSE)

[简体中文](README.md) | English

[Results](#results) • [Quick start](#quick-start) • [How it plays](#how-it-plays) • [Evaluation harness](#evaluation-harness) • [Documentation](#documentation)

</div>

JimboMind asks one question: on Balatro's Gold Stake, using only what a player can see, how often can an agent win with each of the 15 starting decks? The repository has two parts:

- **The agent**: a single network plays the whole run, with the same weights for all 15 decks. It was trained without human games and without anyone else's weights.
- **The evaluation harness**: it shows an agent only what a player can see, judges wins independently, and checks the simulator step by step against the original game scripts.

## Results

Gold Stake win rate of agent v1 in the simulator, averaged over the win rates of the 15 decks:

| Mode | Games | Win rate | 95% lower bound | Weakest deck (Black) |
| --- | ---: | ---: | ---: | ---: |
| Plain | 45,000 | **75.57%** | 75.19% | 44.1% |
| Thinking ahead when unsure | 4,590 | **81.22%** | 80.12% | 50.7% |

<details>
<summary>Win rate of each deck</summary>

| Deck | Blue | Yellow | Ghost | Magic | Zodiac | Red | Checkered | Green |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 88.9% | 88.5% | 83.0% | 82.9% | 81.7% | 79.8% | 76.7% | 75.5% |
| Thinking | 89.2% | 93.1% | 89.2% | 87.6% | 84.6% | 85.3% | 83.3% | 86.3% |

| Deck | Abandoned | Anaglyph | Erratic | Painted | Nebula | Plasma | Black |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 75.0% | 74.7% | 74.2% | 73.1% | 68.3% | 67.2% | 44.1% |
| Thinking | 81.7% | 81.4% | 80.1% | 80.4% | 73.2% | 72.2% | 50.7% |

3,000 games per deck in plain mode, 306 per deck when thinking ahead.

</details>

- **Unused openings.** The seed range of the exam took no part in training or in choosing a version. Thinking ahead was tested on the first 4,590 of these games; plain mode wins 76.25% of the same openings.
- **No peeking.** In plain mode, what the player cannot see, such as the order of the deck, was changed 788,480 times, and the agent's choice never changed. When thinking ahead, 6 of 61,443 changes led to another choice; the [record of checks](docs/own-agent.md#成绩) explains why and shows the control.
- **True to the original game.** 150 games, 61,840 commands in all, were replayed one by one in the original Lua scripts. The state after every step and the outcome of every game matched the simulator.

> [!NOTE]
> These results come from the agent's own exam program, not from this repository's [formal evaluation](docs/formal.md), and the agent has not played in the game client. The engine proposes plays to the network, and thinking ahead calls the network many times. The [glossary](GLOSSARY.md) counts both as inference aids, so neither row is a pure-model win rate.

## Quick start

You need Linux, an NVIDIA GPU with CUDA, [uv](https://docs.astral.sh/uv/), stable Rust and a C compiler such as gcc.

```bash
git clone --branch own-agent-v1 https://github.com/qiyi71w/JimboMind.git
cd JimboMind
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[agent]" ./native
curl -LO https://github.com/qiyi71w/JimboMind/releases/download/own-agent-v1/own-agent-v1.pt

# 10 games per deck, 150 in all
.venv/bin/python -m jimbomind.own.exam own-agent-v1.pt --first 7700000000010 --games 150
```

The last command prints one line of JSON with the overall win rate and the wins of each deck. On an RTX 5070 Ti laptop it takes about 18 seconds and wins 112 games; on another GPU a few games may end differently.

> [!TIP]
> Add `--think 8,8,8` to have the agent think ahead when it is unsure. It wins more often but is much slower. To train further from these weights, see [training](docs/own-agent.md#训练).

## How it plays

1. **The engine does the math.** Written in Rust, it computes the exact score of each hand, picks the plays worth considering out of hundreds or thousands, and states the consequences it can work out in advance.
2. **The network decides.** A transformer with 7.56 million parameters reads the table and the candidate actions, scores each action and estimates the chance of winning the run. It chooses among the candidates for blinds, the shop, packs, plays and discards.
3. **It thinks ahead when unsure.** This step is optional: on copies of the run, the hidden cards are dealt again several times, each action is played on for a while, and the one with the best average result is chosen.

The network started from random parameters and played 27.13 million games. The game rules are run by the simulator of [AnteZero](https://github.com/namecallfilter/antezero) (MIT license, copyright of its authors), in [this project's fork](https://github.com/qiyi71w/antezero). For the method and the known limits, see [the agent's page](docs/own-agent.md).

## Evaluation harness

The harness currently evaluates checkpoints in AnteZero's format. The agent above is not connected to it yet.

- **Only what is visible**: the agent runs in its own process and receives only the [visible state](docs/visible-state.md), the network observation and the legal actions at each decision. A [hidden-information invariance check](docs/evaluation.md#隐藏信息不变性检验) tests whether it uses anything else.
- **Independent judging**: a separate judge decides from the game's trajectory whether the run was won. Reports give win rates with intervals for each deck and overall, and can compare two checkpoints game by game.
- **Inference aids on a budget**: [aids](docs/inference.md) such as lookahead and joker ordering are charged for their computation, stop when the budget runs out, and can be switched on or off one by one.
- **Checked against the original**: the simulator is [compared step by step](docs/parity.md) with the original game running headless, and agents can also play directly on the original.
- **One shot at a formal evaluation**: a [held-out batch](docs/heldout.md) is publicly committed to before it is used, and becomes part of the development panel afterwards.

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
| The agent's results, weights, training and limits | [Own agent](docs/own-agent.md) |
| Installing and updating | [Installation](docs/install.md) |
| Evaluation, statistics and all commands | [Evaluation](docs/evaluation.md) |
| The fields an agent can see | [Visible state](docs/visible-state.md) |
| Lookahead, joker ordering and the compute budget | [Inference aids](docs/inference.md) |
| Requirements and steps of a formal evaluation | [Held-out batches](docs/heldout.md), [Formal evaluation](docs/formal.md) |
| Comparison with the original game | [Parity](docs/parity.md) |
| Training checkpoints on Colab | [Colab](docs/colab.md) |
| How the code is organized, how to run the tests | [Architecture](docs/architecture.md), [Development](docs/development.md) |
| What the terms mean exactly | [Glossary](GLOSSARY.md) |
