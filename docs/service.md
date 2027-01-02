# 本地推理服务

推理包让[智能体](agent.md)在没有显卡、没有联网的电脑上给出建议。它是一个本地子进程，从标准输入读局面，向标准输出写动作，每行一个 JSON 对象。它不认识游戏，不执行动作，也不在磁盘上留下任何内容；读取局面、核对和执行都由客户端负责。

## 支持范围

- Windows x64 和 Linux x64，只用 CPU。解压后 Windows 包约 580 MB，Linux 包约 830 MB，自带解释器、torch 和权重，运行内存约 400 MB。
- 普通模式和原版 1.0.1o 的规则，难度 1～8，15 副起始牌组，底注不高于 8。挑战和无尽模式不支持。Hieroglyph 和 Petroglyph 会让底注降到 1 以下，这样的局面照常支持。
- 权重只在金注上训练。其他难度可以给出建议，但没有为它们训练。
- 同一局面在两个平台上可能选择不同的动作，因为浮点计算的末位有差别。

## 启动

包的根目录有 `manifest.json`。按其中的 `entry` 启动：第一项和最后一项是包内的相对路径，其余是参数。逐项传给系统，不要拼成一条 shell 命令，路径里可以有中文和空格。`--threads N` 可改线程数，默认 4。

| 清单字段 | 含义 |
| --- | --- |
| `package`、`platform`、`protocol` | 包名、平台、协议版本 |
| `entry` | 启动命令 |
| `source` | 构建所用的完整提交号 |
| `stakes` | 支持的难度 |
| `scope` | 支持范围的说明 |
| `engine`、`inputs` | 引擎源码的摘要，以及[输入版本](agent.md#权重) |
| `weights`、`sha256` | 权重的文件名和 SHA-256，启动时核对 |
| `extension`、`python`、`torch`、`numpy`、`device`、`threads` | 原生模块的文件名、运行环境的版本和默认设置 |

启动失败时输出 `{"v":1,"event":"fatal","code":"…"}` 并以 2 退出。`code` 为 `missing_file`、`weights_corrupt`、`engine_mismatch`、`inputs_mismatch`、`runtime_mismatch` 或 `startup_failed`。

## 消息

每条消息都带 `"v":1`。客户端发送的一行最长 1 MiB。标准错误只供排查，须另行读走，以免写满管道。

### 握手和退出

```text
→ {"v":1,"op":"hello","need":["visible-v2","counts-v1","targets","immediate","rollout","cancel","chances-v1"]}
← {"v":1,"event":"ready",…}
→ {"v":1,"op":"quit"}
← {"v":1,"event":"bye"}
```

`need` 列出客户端需要的能力，缺任何一项都会得到 `reject`，错误码 `capability`。`ready` 带有清单的全部字段、实际线程数和全部能力。关闭标准输入等同于 `quit`。

### 登记页面

```text
→ {"v":1,"op":"page","game":"g1","n":7,"command":"play 31","turned":[{"slot":2,"card":{…}}],"visible":{…},"counts":null}
← {"v":1,"event":"page","game":"g1","n":7,"counts":{…}}
← {"v":1,"event":"page-error","game":"g1","n":7,"code":"…"}
```

每当局面稳定下来，客户端登记一次，再询问。每条命令之后的局面都要登记，移动一张牌也是一条命令。

| `command` | `counts` | 含义 |
| --- | --- | --- |
| null | null | 从空计数开始 |
| null | 有值 | 这份计数就是当前页面的计数。用于读档、进程重启，以及没有命令的页面变化 |
| 有值 | null | 从本进程的上一页继续，`game` 相同，`n` 正好加 1 |
| 有值 | 有值 | 不允许 |

- `game` 是客户端为一局取的标识，1～96 个可打印字符。`n` 是从 0 起的整数。
- `command` 是引擎的命令文本，槽号从 0 起，选中的手牌写成位掩码：

  | 命令 | 参数 |
  | --- | --- |
  | `select`、`skip`、`reroll_boss`、`cash_out`、`reroll`、`end_shop`、`skip_pack` | 无 |
  | `play`、`discard` | 手牌掩码 |
  | `use`、`buy_use`、`pick` | 消耗牌、货架或包牌的槽号，手牌掩码（不选牌为 0） |
  | `buy`、`redeem`、`open`、`sell_joker`、`sell_consumable` | 槽号 |
  | `move_hand`、`move_joker` | 原槽号，新槽号 |
  | `sort` | 0 按点数，1 按花色 |

- `turned` 列出这条命令翻开的背面手牌：`slot` 是上一页手牌的槽号，`card` 是翻开时、尚未改动的牌面，写法与 `visible.unseen.cards` 的一项相同。打出的牌和被消耗牌改动的牌会翻开；弃掉的牌，以及用蜡封牌、Aura、Cryptid 和 The Hanged Man 选中的牌不会。
- 登记新页面时，还没结束的询问以 `superseded` 结束。
- 登记失败后，包丢弃当前页面，等下一次登记。`code` 只供排查：

  | 错误码 | 含义 |
  | --- | --- |
  | `invalid` | 消息不合法，或命令指向页面上没有的东西 |
  | `order` | 序号或对局接不上。前后两页的内容与命令矛盾时，只有计数因此算不下去才会报这个错误，客户端不能靠它发现漏掉的命令 |
  | `turned` | 缺少或多出翻开的牌 |
  | `page` | 页面不合法或不支持 |
  | `counts` | 计数的版本不认识、内容损坏，或与这一页的牌矛盾，例如打出的张数比牌组里的还多 |

- `game` 或 `n` 本身不合法时无从对应，返回 `reject`，同样丢弃当前页面。

### 公开计数

有三件事玩家看得到经过，但某一页上不会列出：最近一次打开的补充包能选几张，本底注每种牌面打出了几张，以及 Loyalty Card 有几手没有计入。包从页面和命令算出这些公开计数，连同后续计算需要的其他状态，放在 `counts` 里交回。

- 客户端只需保存和交回，不要解析或改动。同样的状态总是得到同样的内容，其中没有 null 和空数组。
- 读档或重启进程后，用 `command` 为 null 的登记交回该页的计数，此后的计数和建议与没有中断时相同。
- 从空计数开始也能给建议，只是在本底注余下的时间里少一些依据。
- 内容只来自玩家可见的信息。

### 询问

```text
→ {"v":1,"op":"ask","game":"g1","point":"p3","id":12,"page":7,"targets":{…},"previous":"play 31","ready":true,"think":true,"budget_ms":1500}
← {"v":1,"event":"immediate","game":"g1","point":"p3","id":12,"action":{…},"phase":"Round","history":false,"restore_ms":1.5,"ms":7.2,"win":0.871,"likes":[{"p":0.48,"steps":[…]},…]}
← {"v":1,"event":"thinking",…}
← {"v":1,"event":"update",…,"stage":1,"action":{…}}
← {"v":1,"event":"end",…,"reason":"complete","stage":3,"triggered":true,"action":{…},"ms":412.0}
→ {"v":1,"op":"cancel","game":"g1","point":"p3","id":12}
```

- `page` 必须等于最近登记成功的 `n`，`game` 与它相同，否则返回 `reject`，错误码 `stale`。`id` 在进程内严格递增。新的询问会结束上一个。
- `targets` 有 `hand`、`jokers`、`consumables`、`shop_jokers`、`shop_vouchers`、`shop_booster`、`pack_cards` 七个数组，与页面上的各区逐项对应，每项是客户端为那张牌取的名字，全部互不相同。动作用这些名字指明对象。
- `previous` 是上一条已确认的命令，不知道时为 null。
- `think` 为 false 时只给即时建议。为 true 时，拿不准的决策接着[推演](agent.md#推演)，每完成一个阶段发一次 `update`。`budget_ms` 是即时建议发出后的时限，0～60000，可以省略；到时采用最后一个完成阶段的动作，一个阶段都没完成时就是即时建议。

`action` 的 `steps` 按次序执行：

- `move`：把 `ref` 移到 `anchor` 的前面或后面（`side`），后面的步骤按移动后的次序理解。
- `play`、`discard`：`cards` 是选中的手牌。
- 有对象的动作带 `zone` 和 `ref`，需要选手牌时另有 `cards`。其余动作只有 `op`。
- `sale_prefix` 为 true 表示先卖后买，这里只给出卖的一步，卖完要重新登记和询问。

`immediate` 另有两个字段（能力 `chances-v1`），说明网络在推演之前怎样看这个局面。有两个以上选项时都给出；只有一个选项时都不给，因为网络没有学过这类局面。`thinking`、`update` 和 `end` 不带这两个字段。

- `win`：通关估计，即从当前局面起通过底注 8 的 Boss 盲注的概率，0～1。低难度的数字已经[换算](#通关估计的换算)。
- `likes`：网络选择各个动作的概率 `p`，从高到低排列，省略低于 0.001 的动作，所以总和可能略小于 1。`steps` 的格式与 `action` 的 `steps` 相同。这是动作之间的取舍，不是各动作的胜率；推演可能改选其他动作。

| `end` 的 `reason` | 含义 |
| --- | --- |
| `off`、`forced`、`not_triggered` | 没有要求推演；只有一种选择；有把握，不必推演 |
| `complete`、`deadline` | 推演完成；到了时限 |
| `cancelled`、`superseded`、`shutdown` | 被取消；被新的询问或页面取代；进程退出。`action` 为 null |

`error` 表示这个局面没有建议，例如对局已经结束（`terminal`）或 `targets` 与页面对不上（`stale_target`）。`reject` 表示消息没有被受理，例如 `protocol`、`handshake_required`、`stale` 或 `invalid`。

### 通关估计的换算

权重只在金注上训练，会低估低难度的通关机会。设网络的估计为 `p`，先限制在 0.0001～0.9999，再取 `sigmoid(a · ln(p / (1 − p)) + b)`：

| 难度 | a | b |
| --- | ---: | ---: |
| 1、2、3 | 1.18 | 2.93 |
| 4、5 | 1.15 | 1.39 |
| 6、7、8 | 不换算 | 不换算 |

换算只用于 `win`，选择动作、推演和 `likes` 都用原值。系数由红牌组的对局求出，只适用于这份权重；更换权重时须重新计算，并修改 `service.py` 的 `FITTED`。

## 页面

`visible` 的格式名为 `visible-v2`，字段清单和检查都在 `src/jimbomind/own/visible_live.py`：`project()` 由模拟器导出的完整局面生成页面，`accept()` 逐字段检查收到的页面，多出或缺少任何字段都会拒绝。这个格式与评测框架的[可见局面](visible-state.md)是两回事。

- 玩家分不清的牌合成一份库存 `unseen`：待抽的牌、背面手牌和背面弃牌。`cards` 是全部牌面，`draw` 和 `discarded` 是待抽和背面弃牌的张数。包会重排库存，不依赖收到的次序。
- 背面手牌在 `hand` 里只有 `{"unknown":true,"highlighted":…,"forced_selection":…}`。翻面的小丑在 `jokers` 里是 `{"unknown":true}`，`hidden_jokers` 给出它们的集合，不说哪张在哪里。
- 手牌、弃牌和库存里的牌没有价格，也没有逐张的打出标记。石头牌没有点数和花色。
- `pack_choices` 只在补充包打开时有值，其余时候为 null。另外两项公开计数 `played` 和 `loyalty_missed` 不属于客户端发送的页面，带上就会被拒绝，由包自己补。
- 种子、随机状态、牌序和内部编号不在页面里。

## 构建

`package/build.py` 在目标平台上构建，需要独立发行的 CPython 3.12.13（例如 uv 安装的）和[编译原生模块](install.md#jimbomind-智能体)的工具链；Windows 使用 MSVC 工具链。下面的 `ROOT` 是仓库外的一个目录。

```bash
# 每个平台准备一次；Windows 另加 --crt <Visual Studio>\VC\Redist\MSVC\<版本>\x64\Microsoft.VC145.CRT
python package/build.py ROOT --prepare
uv pip install --python 3.12 --target ROOT/build/site --torch-backend cpu torch==2.10.0+cpu numpy==2.3.5
cp jimbomind-v2.pt ROOT/build/

python package/build.py ROOT 01
```

- 结果在 `ROOT/runs/01/jimbomind-v2-pilot2/<平台>/`，整个目录可以搬走。Linux 包里的引擎在构建机器上编译，不能在 glibc 更旧的系统上运行。
- 源码必须来自一个提交：工作区没有改动，或者是 `git archive` 导出的目录，提交号随导出写入 `package/SOURCE`。两个平台用同一个提交，清单的 `source` 和 `engine` 应当相同。
- 随包分发的第三方组件都附许可文本，`licenses/components.json` 列出每个组件的名称和许可文件。Python 包的许可取自包本身，Rust crate 和标准库的取自构建时的源码和工具链，其余的原文在仓库的 `package/licenses/`，包括 CPython、numpy 和 torch 源码里其他作者的声明。那里的原文对应固定的 Python、torch 和 numpy 版本，版本不同或缺少任何一份时构建失败。
- 解释器里服务用不到的 tkinter、`_dbm` 和 ensurepip 不随包分发，它们会另外带入 Tcl/Tk、Berkeley DB 和 pip。
- 程序核对权重的 SHA-256，再用包自带的解释器导入包里的模块，清单里的版本、难度和引擎摘要取自这次导入。权重在服务启动时才加载。
