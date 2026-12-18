# 安装与更新

## 依赖

- Linux x86_64，Python ≥ 3.12，[uv](https://docs.astral.sh/uv/)，构建 wheel 时需要 Docker。
- 模拟器：本项目的 AnteZero 分叉 [`qiyi71w/antezero`](https://github.com/qiyi71w/antezero)，提交 `87d4e9eba272127c11b2db6f1b9263d88450d36d`。它在上游 `4475dad` 之上改了这几处：训练开局只用训练桶种子；封装层能交出局面副本（`BalatroCoreEnv.game()`），也能原地重抽隐藏信息（`resample_hidden_into`），能在给定的局面上开局（`reset_game_into`）并复制自身（`clone`），局面能读写上一手牌的得分、筹码与倍率（`Game.last_hand`，局面导出里没有这几项）；封装层观测中的本底注优惠券要等商店展示后才给出，石头牌不给点数和花色（大理石小丑生成的石头牌，点数花色随机，玩家看不到）；另有三处规则按原版改正（Familiar、Grim、Incantation 生成的牌不算加入牌组，摧毁时不刷新减益；小丑栏满时可以在商店里买下立即使用 Ankh，钱花掉、牌没了；每局第一个商店必有的 Buffoon 包按未改动的原版发 `p_buffoon_normal_1` 或 `_2` 画面变体，上游总发 `_1`）。观测的布局和维度与上游相同。Rust 扩展 `antezero_sim` 在本机 manylinux 容器中编成一份 `abi3` wheel；运行版本记为"分叉提交 + 该 wheel 的 SHA-256"。wheel 不进仓库。
- 智能体代码：同一提交的 `antezero-agent` Python 包（网络结构与检查点格式，与上游 `4475dad` 相同），从 Git 直接安装，不带依赖（它声明的 `wandb` 等训练依赖评测用不到）。
- `jimbomind[agent]` 安装智能体需要的 `torch` 和本机解包评测记录需要的 `zstandard`。

## 构建模拟器 wheel

```bash
git clone https://github.com/qiyi71w/antezero antezero
git -C antezero checkout 87d4e9eba272127c11b2db6f1b9263d88450d36d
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
  "antezero-agent @ git+https://github.com/qiyi71w/antezero@87d4e9eba272127c11b2db6f1b9263d88450d36d#subdirectory=agent"
uv pip install --python .venv/bin/python -e ".[agent]"
```

`jimbomind eval`、`jimbomind replay`、`jimbomind last-hand` 和 `jimbomind pair` 的 `--sim-wheel` 必须指向已安装的那份 wheel：框架逐文件核对后，才把它的哈希写进记录，或与要重放的运行的版本比对。`last-hand` 检查旧版本跑出的运行时，另用 `--sim-commit` 给出那份 wheel 的分叉提交。

训练驱动（`python -m jimbomind.train`）另需 `jimbomind[train]`（pyyaml、zstandard），以及分叉同一提交的 `agent/` 目录（基线配置、嵌入初值表、人类起始池）。Colab 运行时上的环境由控制端从归档安装，见 [Colab 训练与运行器](colab.md)。

## 原版对拍工具

[原版对拍](parity.md)的 `jimbomind-parity` 是 Rust 程序，跑准入对拍要在 Windows x86_64 上构建，需要：

- Rust stable 的 MSVC 工具链，以及 Visual Studio 生成工具的 C++ 组件（链接器）。依赖从 GitHub 取分叉的 `sim` 与 `oracle` crate，钉在上面的分叉提交。
- 自己的 Balatro 1.0.1o 副本：游戏目录里的 `lua51.dll`，以及从 `Balatro.exe` 解出的游戏脚本（`Balatro.exe` 末尾附带一个 zip 包）。游戏文件留在本机，不进仓库。

```powershell
python -m zipfile -e "<Balatro 目录>\Balatro.exe" "<脚本目录>"
$env:BALATRO_LUA51 = "<Balatro 目录>\lua51.dll"
$env:BALATRO_SRC = "<脚本目录>"
cargo build --release --locked --manifest-path parity/Cargo.toml
parity\target\release\jimbomind-parity.exe version
```

`version` 输出可执行文件、`lua51.dll` 与游戏脚本的哈希，并试载无界面原版。`diagnose` 和 `report` 不需要游戏文件，在 Linux 上同样构建即可运行。

[原版评测](evaluation.md#原版评测与逐局配对)在 WSL 中运行 `jimbomind vanilla`，用的是同一个 Windows 构建：`--bridge` 给出 `jimbomind-parity.exe` 的 WSL 路径，`--lua51` 与 `--scripts` 给出上面两个 Windows 路径，命令经 `WSLENV` 把它们作为 `BALATRO_LUA51`、`BALATRO_SRC` 传给桥。

## 真实客户端

[真实客户端冒烟](parity.md#真实客户端冒烟)的 `parity/client/replay.py` 在 Windows 上驱动装了模组的游戏。模组版本固定为：

| 组件 | 版本 | 来源 |
| --- | --- | --- |
| Lovely | 0.9.0 | Windows 发布包中的 `version.dll` |
| Steamodded | `1.0.0~BETA-1503a` | 标签 `1.0.0-beta-1503a` 的源码包 |
| BalatroBot | 1.5.2 | 1.5.2 发布的源码包（模组清单写的是 1.5.1）与 PyPI 上的 Python 包 |
| 桥与伴随模组 | 分叉提交 `87d4e9e` | 分叉的 `bridge/` 与 `mod/` |

准备：

1. 复制一份游戏目录，把 Lovely 的 `version.dll` 放进去。不要改自己的正式安装。
2. 另建一个用户数据目录（下称 `APPDATA_DIR`），在 `APPDATA_DIR\Balatro\Mods` 下放 Steamodded（`smods`）和 BalatroBot（`balatrobot`）。伴随模组由桥在启动时从分叉的 `mod/` 装进去。`APPDATA_DIR\Balatro` 里放一份完成教程的 `settings.jkr` 和要用的档案目录，不要指向自己的正式用户数据目录。
3. 装桥（需要 Python 3.14，它依赖 `balatrobot==1.5.2`），取出同一提交的伴随模组，然后重放：

```powershell
uv venv --python 3.14 venv-client
uv pip install --python venv-client\Scripts\python.exe `
  "antezero-bridge @ git+https://github.com/qiyi71w/antezero@87d4e9eba272127c11b2db6f1b9263d88450d36d#subdirectory=bridge"
git clone https://github.com/qiyi71w/antezero <分叉目录>; git -C <分叉目录> checkout 87d4e9eba272127c11b2db6f1b9263d88450d36d
venv-client\Scripts\python.exe parity\client\replay.py --run <运行目录> --game <游戏副本> --appdata <APPDATA_DIR> --mod-src <分叉目录>\mod
```

`replay.py` 设置 `APPDATA`、`LOVELY_MOD_DIR`、`BALATRO_GAME_DIR`，并关掉 SDL 的 HIDAPI 与 Raw Input 手柄驱动（`SDL_JOYSTICK_HIDAPI=0`、`SDL_JOYSTICK_RAWINPUT=0`）：在部分机器上它们会让装了 Steamodded 的游戏在第二次启动起建不出窗口（Steamodded issue 404、536），重放不用手柄。

## 更新

- 模拟器换版本（换提交或重新构建 wheel）：构建新 wheel，用 `uv pip install --reinstall` 装进环境，之后的评测用新的 `--sim-wheel`。运行目录绑定模拟器版本，换版本后要用新的运行目录，旧目录不能续跑；记录只能在它们自己的模拟器版本上重放。换提交时，`parity/Cargo.toml` 的 `rev` 与 `parity/src/main.rs` 的 `FORK_COMMIT` 一起改成新提交，重新构建 `jimbomind-parity`，再跑一遍准入对拍。
- 正式模拟器场地只接受已准入的归档 wheel。核对构建来源并完成准入对拍后，在 `src/jimbomind/versions.py` 一起钉定分叉提交 `FORK_COMMIT` 和该归档文件的 `ADMITTED_WHEEL_SHA256`。同一提交的本地重建可用于开发，但哈希不同时不能替代正式构建。
- JimboMind 自身：拉取新代码后重新执行最后一条安装命令。
