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

- 分桶向量、开发面板、判定器、统计：纯单元测试。
- 故障、续跑与隔离：用真实的智能体进程（`tests/agents/scripted.py`）。故障与续跑配合脚本化的环境，隔离与重放用真实模拟器；没装 `antezero_sim` 时，真实模拟器的测试会跳过。
