# JimboMind

JimboMind 衡量智能体在 Balatro 1.0.1o 金注难度下、只用玩家可见信息打通全部 15 副起始牌组的能力。

## 状态

开发中。现有部分是模拟器上的纯模型评测：对 AnteZero（上游提交 `4475dad`）格式的检查点，在开发面板上用纯模型贪心对局，由独立判定器从轨迹判定金注通关，逐开局落盘，并给出各牌组与全牌组金注胜率及区间、两个检查点的逐局配对差。

## 快速上手

需要 Linux、Python ≥ 3.12，以及本地构建的 AnteZero 模拟器 wheel（构建见[安装与更新](docs/install.md)）。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python <antezero_sim wheel> --no-deps \
  "antezero-agent @ git+https://github.com/namecallfilter/antezero@4475dadcdebca50653143f1a6d8185f82c69ddc3#subdirectory=agent"
uv pip install --python .venv/bin/python -e ".[agent]"

# 开发面板每副前 10 局（共 150 局），纯模型贪心
.venv/bin/jimbomind eval --checkpoint runs/100/ckpt.pt --sim-wheel <antezero_sim wheel> \
  --out evals/u1000 --per-deck 10
.venv/bin/jimbomind report evals/u1000
```

## 文档

- [评测](docs/evaluation.md)：开局与开发面板、独立判定器、进程隔离、故障处理、逐开局记录与续跑、统计口径和命令。
- [安装与更新](docs/install.md)：构建模拟器 wheel、安装、换版本。
- [开发](docs/development.md)：测试。
- [架构](docs/architecture.md)：模块划分与进程边界。
- [术语表](GLOSSARY.md)。

## 许可

[MIT](LICENSE)。评测使用的 AnteZero 同为 MIT 许可，版权归其作者。
