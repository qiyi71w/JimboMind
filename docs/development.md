# 开发

## 环境

先按[安装与更新](install.md)构建模拟器 wheel 并装好环境，再装测试依赖：

```bash
uv pip install --python .venv/bin/python -e ".[agent]" pytest
```

## 测试

```bash
.venv/bin/python -m pytest -q
```

- 分桶向量、开发面板、判定器、统计、计数原语的计费：纯单元测试。
- 故障、续跑、隔离与预算强制：用真实的智能体进程（`tests/agents/scripted.py`，含按预算花费、故意变慢和回复格式错误的假智能体）。故障、续跑和预算配合脚本化的环境；隔离、重放、可见局面投影、隐藏信息不变性检验、解码器与解码往返检验，以及推理辅助的计费与决策用真实模拟器，没装 `antezero_sim` 时这些测试会跳过（推理配置与分配的测试 `tests/test_inference.py` 不需要模拟器）。
- 原版评测的配对与门槛：门槛判定（5% 的边界、无翻转时的 3/N 上界、有翻转时的配对差、原版胜率）是纯单元测试；配对用一个替身环境代替桥（模拟器上对局，在指定决策点注入接口偏差、改动观测或登记规则偏差），检查归类、第一个分歧点、未完成比较的列表和门槛结论。
- Colab 控制端（`tests/test_colab.py`）：运行时是本地目录，控制端自己的启动、轮询脚本和 rsync 照常在上面执行；账号用量、Drive 与训练驱动（`tests/agents/fake_trainer.py`）是替身。覆盖受控中断后从镜像续训、清理旧检查点前的 Drive 哈希核对、连续无进展暂停、封顶停车与学习曲线、空闲释放，以及 CU 的记账与分摊。真实 Colab 上的运行见 [Colab 训练与运行器](colab.md)。

原版对拍工具：

```bash
cargo test --release --manifest-path parity/Cargo.toml
cargo clippy --release --all-targets --manifest-path parity/Cargo.toml
```

单元测试只覆盖计划（准入与冒烟的种子都在训练桶、互不重复、各牌组两半各半）、判定器（含从客户端局面判定、不看游戏的 `won` 标志）、存档的压缩往返、对局记录的截断读回、故障重放（可捕获的故障与工作进程崩溃共用每局至多 3 次的尝试；为留有旧格式崩溃记录 `crashes.jsonl` 的运行重写报告时拒绝）、传给原版的 Lua 长字符串，以及原版评测桥：读回局面上新建的封装层与一路对局的封装层逐决策点读出相同的观测（7 副牌组、两种 `reorder_mask`），执行了别的动作与改动过的读回能分辨开，卡包画面变体的识别。对拍、夹具、冒烟和原版评测本身要在 Windows 上用游戏文件运行，见[原版对拍](parity.md)。
