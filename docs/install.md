# 安装与更新

## 依赖

- Linux x86_64，Python ≥ 3.12，[uv](https://docs.astral.sh/uv/)，构建 wheel 时需要 Docker。
- 模拟器：本项目的 AnteZero 分叉 [`qiyi71w/antezero`](https://github.com/qiyi71w/antezero)，提交 `1edc58493f11042a91d7c40895706ead19cd5bc6`。它在上游 `4475dad` 之上改了这几处：训练开局只用训练桶种子；封装层能交出局面副本（`BalatroCoreEnv.game()`），也能原地重抽隐藏信息（`resample_hidden_into`）；封装层观测中的本底注优惠券要等商店展示后才给出，石头牌不给点数和花色（大理石小丑生成的石头牌，点数花色随机，玩家看不到）。观测的布局和维度与上游相同。Rust 扩展 `antezero_sim` 在本机 manylinux 容器中编成一份 `abi3` wheel；运行版本记为"分叉提交 + 该 wheel 的 SHA-256"。wheel 不进仓库。
- 智能体代码：同一提交的 `antezero-agent` Python 包（网络结构与检查点格式，与上游 `4475dad` 相同），从 Git 直接安装，不带依赖（它声明的 `wandb` 等训练依赖评测用不到）。
- 智能体进程需要 `torch`（`jimbomind[agent]`）。

## 构建模拟器 wheel

```bash
git clone https://github.com/qiyi71w/antezero antezero
git -C antezero checkout 1edc58493f11042a91d7c40895706ead19cd5bc6
mkdir -p wheel-build
docker run --rm -v "$PWD/antezero:/io:ro" -v "$PWD/wheel-build:/out" -e CARGO_TARGET_DIR=/out/target \
  -e OWNER="$(id -u):$(id -g)" --entrypoint sh \
  ghcr.io/pyo3/maturin@sha256:50bf2ff99eeff7b09332bad9baf4a5e925e2502304ae2f88f48ce8c06fd9957c \
  -c 'maturin build --release --locked -m sim/py/Cargo.toml -o /out/wheels; rc=$?; chown -R "$OWNER" /out; exit $rc' \
  && sha256sum wheel-build/wheels/antezero_sim-*.whl
```

构建失败时命令以 maturin 的退出码结束，不输出哈希。成功时得到 `antezero_sim-0.1.0-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`，适用于 Python ≥ 3.10。只为用于训练或评测的钉定提交构建 wheel，并把哈希与 wheel 一起保存。同一提交重新构建出的 wheel 字节不同、哈希也不同，所以各处都安装保存下来的那一份。

## 安装

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python wheel-build/wheels/antezero_sim-*.whl --no-deps \
  "antezero-agent @ git+https://github.com/qiyi71w/antezero@1edc58493f11042a91d7c40895706ead19cd5bc6#subdirectory=agent"
uv pip install --python .venv/bin/python -e ".[agent]"
```

`jimbomind eval` 和 `jimbomind replay` 的 `--sim-wheel` 必须指向已安装的那份 wheel：框架逐文件核对后，才把它的哈希写进记录。

## 更新

- 模拟器换版本（换提交或重新构建 wheel）：构建新 wheel，用 `uv pip install --reinstall` 装进环境，之后的评测用新的 `--sim-wheel`。运行目录绑定模拟器版本，换版本后要用新的运行目录，旧目录不能续跑；记录只能在它们自己的模拟器版本上重放。
- JimboMind 自身：拉取新代码后重新执行最后一条安装命令。
