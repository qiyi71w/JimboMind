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
- Colab 控制端（`tests/test_colab.py`）：运行时是本地目录，控制端自己的启动、轮询脚本和 rsync 照常在上面执行；账号用量、Drive 与训练驱动（`tests/agents/fake_trainer.py`）是替身。覆盖受控中断后从镜像续训、清理旧检查点前的 Drive 哈希核对、连续无进展暂停、封顶停车与学习曲线、空闲释放，以及 CU 的记账与分摊。

JimboMind 智能体（环境见[安装与更新](install.md#jimbomind-智能体)，只有公开计数和本地推理服务的测试需要模拟器 wheel）：

```bash
PYO3_PYTHON=$PWD/.venv/bin/python cargo test --release --manifest-path native/Cargo.toml
.venv/bin/python -m pytest -q tests/test_own_*.py
```

- 原生测试：在随机造的局面上，直接算出的得分和模拟器打出来的完全相同，不靠运气时挣的钱和小丑数字也相同；换掉玩家看不见的东西（牌堆顺序、面朝下的牌、石头牌底下的牌、内部编号）后，桌面、可选动作和引擎的估计不变；给出的动作模拟器都接受，写明的钱和构筑变化与执行后一致。
- Python 测试：许多局并排的接口、局面价值、测试程序的统计、训练的一轮和推演。没装 `jimbomind_native` 时只跑局面价值那一组，其余跳过；训练那一组和另外几项还需要 CUDA 显卡。
- 公开计数（`test_own_counts.py`）：在答案确定的小局面上与真实标记比较。每一页都从交回的计数重新接上，并与不中断的一份逐字节比较。本地推理服务（`test_own_service.py`）：登记的各种错误、八种难度、通关估计的换算，以及用临时权重启动真实进程，检查重启后恢复、过期询问、推演中途换页，以及即时建议里的通关估计和动作概率。没装 `antezero_sim` 时跳过。

原版对拍工具：

```bash
cargo test --release --manifest-path parity/Cargo.toml
cargo clippy --release --all-targets --manifest-path parity/Cargo.toml
```

单元测试只覆盖计划（准入与冒烟的种子都在训练桶、互不重复、各牌组两半各半）、判定器（含从客户端局面判定、不看游戏的 `won` 标志）、存档的压缩往返、对局记录的截断读回、故障重放（可捕获的故障与工作进程崩溃共用每局至多 3 次的尝试；为留有旧格式崩溃记录 `crashes.jsonl` 的运行重写报告时拒绝）、传给原版的 Lua 长字符串，以及原版评测桥：读回局面上新建的封装层与一路对局的封装层逐决策点读出相同的观测（7 副牌组、两种 `reorder_mask`），执行了别的动作与改动过的读回能分辨开，卡包画面变体的识别。对拍、夹具、冒烟和原版评测本身要在 Windows 上用游戏文件运行，见[原版对拍](parity.md)。
