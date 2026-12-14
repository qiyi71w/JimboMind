# 开发

## 依赖

- Linux x86_64，Python ≥ 3.12，[uv](https://docs.astral.sh/uv/)。
- 模拟器：未改动的 AnteZero，上游提交 `4475dadcdebca50653143f1a6d8185f82c69ddc3`。Rust 扩展 `antezero_sim` 在本机 manylinux 容器中编成一份 `abi3` wheel；运行版本记为"上游提交 + 该 wheel 的 SHA-256"。wheel 不进仓库。
- 智能体代码：同一提交的 `antezero-agent` Python 包（网络结构与检查点格式），从 Git 直接安装，不带依赖（它声明的 `wandb` 等训练依赖评测用不到）。
- 智能体进程需要 `torch`（`jimbomind[agent]`）。

## 构建模拟器 wheel

```bash
git clone https://github.com/namecallfilter/antezero antezero
git -C antezero checkout 4475dadcdebca50653143f1a6d8185f82c69ddc3
mkdir -p wheel-build
docker run --rm -v "$PWD/antezero:/io:ro" -v "$PWD/wheel-build:/out" -e CARGO_TARGET_DIR=/out/target \
  --entrypoint sh ghcr.io/pyo3/maturin:latest \
  -c "maturin build --release --locked -m sim/py/Cargo.toml -o /out/wheels; chown -R $(id -u):$(id -g) /out"
sha256sum wheel-build/wheels/antezero_sim-*.whl
```

得到 `antezero_sim-0.1.0-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`，适用于 Python ≥ 3.10。只为用于训练或评测的钉定提交构建 wheel。

## 安装

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python wheel-build/wheels/antezero_sim-*.whl --no-deps \
  "antezero-agent @ git+https://github.com/namecallfilter/antezero@4475dadcdebca50653143f1a6d8185f82c69ddc3#subdirectory=agent"
uv pip install --python .venv/bin/python -e ".[agent]" pytest
```

`jimbomind eval` 和 `jimbomind replay` 的 `--sim-wheel` 必须指向已安装的那份 wheel：框架逐文件核对后，才把它的哈希写进记录。

## 测试

```bash
.venv/bin/python -m pytest -q
```

- 分桶向量、开发面板、判定器、统计：纯单元测试。
- 故障、续跑与隔离：用真实的智能体进程（`tests/agents/scripted.py`）。故障与续跑配合脚本化的环境，隔离与重放用真实模拟器；没装 `antezero_sim` 时，真实模拟器的测试会跳过。
