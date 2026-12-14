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
- 故障、续跑、隔离与预算强制：用真实的智能体进程（`tests/agents/scripted.py`，含按预算花费、故意变慢和回复格式错误的假智能体）。故障、续跑和预算配合脚本化的环境；隔离、重放、可见局面投影和隐藏信息不变性检验用真实模拟器，没装 `antezero_sim` 时这些测试会跳过。
- Colab 控制端（`tests/test_colab.py`）：运行时是本地目录，控制端自己的启动、轮询脚本和 rsync 照常在上面执行；账号用量、Drive 与训练驱动（`tests/agents/fake_trainer.py`）是替身。覆盖受控中断后从镜像续训、清理旧检查点前的 Drive 哈希核对、连续无进展暂停、封顶停车与学习曲线、空闲释放，以及 CU 的记账与分摊。真实 Colab 上的运行见 [Colab 训练与运行器](colab.md)。

原版对拍工具：

```bash
cargo test --release --manifest-path parity/Cargo.toml
cargo clippy --release --all-targets --manifest-path parity/Cargo.toml
```

单元测试只覆盖计划（准入与冒烟的种子都在训练桶、互不重复、各牌组两半各半）、判定器（含从客户端局面判定、不看游戏的 `won` 标志）、存档的压缩往返、对局记录的截断读回，以及传给原版的 Lua 长字符串。对拍、夹具和冒烟本身要在 Windows 上用游戏文件运行，见[原版对拍](parity.md)。
