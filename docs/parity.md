# 原版对拍

`jimbomind-parity`（仓库中的 `parity/`，Rust）在本机 Windows 上把模拟器与无界面原版逐步对拍，在对拍局面上检验封装层观测的隐藏信息，并统计封装层诊断。它也能在一次评测运行（如开发面板评测）的记录上统计封装层诊断，那时以底层引擎的合法动作代替原版的合法动作。此外它做出残局夹具并在三层上检查，并把原版的对局交给真实客户端重放比较。

被测对象是本项目 AnteZero 分叉的一个提交：底层引擎 `Game`，以及训练器接入的封装层 `BalEnv`（Python 中的 `BalatroCoreEnv`）。工具编译时钉在这个提交上（`parity/Cargo.toml` 的 `rev` 与 `src/main.rs` 的 `FORK_COMMIT`），版本见[安装与更新](install.md)。

## 无界面原版

原版由分叉自带的对拍工具（`sim/oracle`）运行：用游戏自带的 `lua51.dll` 执行未改动的游戏脚本，LÖVE 引擎换成空壳，不启动游戏、不读写存档。动作经游戏自己的按钮回调执行，每个动作后推进帧直到游戏等待输入，再导出局面。游戏文件来自使用者自己的游戏副本，不进仓库。

## 准入对拍

一次准入对拍为 15 副牌组各打 100 局，金注，一半由封装层驱动，一半由底层引擎驱动。种子取游戏的种子字符，按局的标签散列得出，只取训练桶的种子，所以不会用到开发面板和留出批所在的保留桶；同一版本的计划（`admission-v1`）每次相同。`--per-deck` 可以改小做冒烟运行，但这样的运行不能让版本通过准入。

两半共同的比较（每个动作之后）：

- 完整局面：牌序、手牌、小丑、商店、卡包、金钱、计分结算和各随机流状态，与分叉的 `difftest` 比较的字段相同。
- 时间线：随机调用、抽牌和移除的顺序。某一项落在别的帧上（动画帧差异）只计数，不算偏差。以游戏结束告终的动作不比时间线（游戏在结束处暂停），单独计数，其局面照常比较。
- 每个决策点比较底层引擎的合法动作集合（`Game::legal_actions`）与原版的合法动作集合，两者必须相等。
- 两侧各用独立判定器（与 `jimbomind` 的判定器同一规则：结束第 8 底注 Boss 回合且底注从 8 变为 9）判定，终局结果必须一致。每个动作后两侧判定器先看到各自的新局面，再比较局面，所以两侧结局不同的局也记下各自的结果。通关即止，通关时的回合结算仍比较一次合法动作集合。

原版的合法动作从游戏自己的按钮判定读出（`G.FUNCS.can_play`、`can_discard`、`can_buy`、`can_buy_and_use`、`can_redeem`、`can_open`、`can_reroll`、`can_select_card`、`can_skip_booster`、`reroll_boss_button`，以及 `Card:can_use_consumeable`、`Card:can_sell_card`），写成模拟器的动作代码。选牌通过临时替换 `G.hand.highlighted` 来尝试，最多选 `highlighted_limit` 张、必须包含被强制选中的牌（The Cerulean Bell），不触发任何事件。另有三处按游戏代码写出：

- 购买时空位不足（`check_for_buy_space`）：按钮可按，但回调只提示、不执行，因此不算合法。
- 小丑栏满时使用持有的或卡包里的 Ankh（`Card:check_use`）：同样只提示、不执行，不算合法。在商店里买下立即使用则合法：`buy_from_shop` 先取走这张牌、扣钱，`use_card` 才拒绝，结果是钱花掉、牌没了。
- Boss 播放减益提示期间，出牌按钮暂时锁住（`blind.block_play`），提示放完即解锁，其他状态不变。这是动画锁，无界面运行不会等它结束，读取时视为已解锁。

小丑与手牌的移动、手牌排序不列入比较的合法动作集合；底层引擎一半会执行它们，所以它们的结果照常比较。

**底层引擎一半**：底层引擎按分叉的随机测试策略对局（随机合法动作，回合中多半前瞻选得分最高的出牌，偶尔移动小丑和手牌、排序），每个动作前以 15% 的概率注入随机场景（小丑、消耗牌、手牌、金钱或优惠券）。

**封装层一半**：封装层在评测设置下对局（金注、通关即止、保留游戏自身的卡死、暗牌隐藏；`reorder_mask` 隔局关、开），由随机驱动选动作：回合中 80% 选封装层能出的得分最高的一手，其余时候在合法动作编号中均匀随机选一个，再随机选牌。封装层每一步实际执行的底层动作（包括为排出牌顺序或指定 Death 方向而做的手牌移动）从它记录的脚本中读出，由一局影子底层游戏和原版逐个执行并比较。另外：

- 每一步之后，封装层自己的游戏必须与影子游戏完全相同。
- 每个决策点，封装层给出的每个动作（每个合法编号及其选牌规则允许的每种选牌，按所选的牌映射成底层动作）都必须在原版合法。不合法即为接口偏差。
- 每一步之后核对封装层实际执行的底层动作，就是该选项映射到的那个动作（按牌的身份比较，不受手牌移动影响）。

## 封装层观测的隐藏信息检验

在封装层一半的每个决策点，从局面副本新建一个评测设置下的封装层，读出观测、选牌观测、合法动作掩码、选牌规格和手牌上下文，再用 `resample_hidden` 重抽隐藏信息（抽牌堆顺序、面朝下的牌、未来随机结果、尚未展示的优惠券）后重读，五项必须逐位相同。每个决策点在 `reorder_mask` 关、开两种设置下各重抽 `--resamples` 次（默认 2）。

同一批局面上另跑一个对照：不隐藏暗牌（`hide_face_down` 关）。对照只计数，它出现差异说明检验看得到重抽改动的内容。

## 封装层诊断

不设门槛，只计数：

- 动作层表达不出的动作：参照的合法动作中，封装层的任何选项都映射不到的，按动作类别（出牌、弃牌、使用、开包选牌、购买等）计决策点数与局数，按牌组和局面（状态；回合中附当前盲注，如 `SelectingHand Psychic`）分列。小丑重排单独计数：允许重排的决策点数（两张以上小丑、可以重排的状态）、封装层给出重排的点数、被 `reorder_mask` 屏蔽的点数及比例。
- 死局：封装层判了死局（没有可用动作而结束）时，底层引擎仍有合法动作的局，按状态与牌组分列。
- 受影响的局：有表达不出的动作或上述死局之一的局数及比例（两类的并集）。

在准入对拍中，表达不出的动作以原版的合法动作为参照。在评测运行上（`diagnose`），参照是底层引擎的合法动作：它与原版相等这一点只在准入对拍的局面上核对过，所以结果标为代理（proxy）。

## 结论

报告的 `passed` 为真才算通过：`checks` 中的两项条件为真，其余计数全为零。

| 检查 | 含义 |
| --- | --- |
| `full_admission_plan` | 运行的计划是 `admission-v1`，每副牌组 100 局 |
| `hidden_check_resampled` | 两种 `reorder_mask` 设置下隐藏信息检验都实际重抽过 |
| `missing_games` / `unplanned_records` | 计划中没有记录的局 / 不在计划中的记录 |
| `diverged_games` | 局面或时间线顺序不一致、模拟器拒绝自己给出的动作、封装层与影子游戏不一致、封装层执行了非底层动作的局 |
| `env_fault_games` | 原版执行出错或卡住、模拟器 panic、工作进程崩溃，从头重放 2 次后仍失败的局 |
| `truncated_games` | 到动作上限仍未结束的局（没有观察到终局，不能算作完整的一局） |
| `legal_set_mismatches` | 底层引擎与原版合法动作集合不同的决策点 |
| `judge_disagreements` | 两侧判定器终局结果不同的局 |
| `wrapper_offers_outside_vanilla` | 封装层给出原版不合法动作的决策点（接口偏差） |
| `wrapper_mapping_mismatches` | 封装层执行的底层动作与其选项不符的步 |
| `hidden_information_diffs` | 两种 `reorder_mask` 设置下隐藏信息重抽后有差异的次数 |

不一致的局把历史（起始行加逐条动作代码）写到 `histories/`，可以用分叉的 `replay` 工具重放定位。工具对任何偏差都判为不通过，不替人定性：偏差是否为实质偏差，按[术语表](../GLOSSARY.md)判断。非实质的规则偏差登记后排期修复；修复在分叉中完成，换新版本后两半重跑。

## 残局夹具

`fixtures-build` 在无界面原版里做出 4 个金注红牌组存档（版本 `endgame-fixtures-v1`），都停在第 8 底注的 Boss 之前。做法是原版开一局（种子按夹具名散列，取训练桶），由游戏自己的 `save_run` 写出存档文本，只改其中的数据值：底注、回合数、盲注状态、Boss、每回合出牌与弃牌次数、金钱、各牌型的筹码与倍率。改完像游戏一样压缩，写成 `.jkr`。`mr_bones` 在存档前按注入的方式加一张 Mr. Bones。不使用调试菜单的 "Win this Run"。

| 夹具 | 第 8 底注 Boss | 设计 | 预期判定 |
| --- | --- | --- | --- |
| `lose` | Cerulean Bell | 每手远低于 400,000 | 负 |
| `win` | Violet Vessel | 任何一手都是 1e24 | 胜；训练层一路打过第 16 底注 Boss |
| `mr_bones` | Verdant Leaf | 只打出 200,000，由 Mr. Bones 救下 | 胜 |
| `endless_loss` | Verdant Leaf | 405,000 过 Boss，接着在无尽模式第一个盲注（460,000）输掉 | 胜（评测在通关处停止） |

`fixtures.json` 记下每个夹具的文件、SHA-256、种子、全部编辑（路径、原值、新值）和预期结果，`<名>.base.txt` 是编辑前的存档文本。

`fixtures-run` 先按 `fixtures.json` 核对夹具的 SHA-256，再在三层上检查每个夹具：

- 训练层：封装层用 AnteZero 基线的训练设置（通关后在无尽模式打到第 16 底注 Boss 倒下、跳过游戏自身的卡死、3000 步）从夹具开打。记录的胜负、最后的底注须符合预期，独立判定器须同意，胜局判在底注 8→9 的那一步。
- 模拟器统计：封装层在评测设置下（通关即止）对局，独立判定器从轨迹判定，须与封装层自己的胜负和预期一致。
- 原版：夹具按游戏继续存档的方式载入（`G:start_run{savetext}`），模拟器从载入后的原版局面读回（`Game::from_dump`，即分叉的 `load_state`）。原版执行训练层实际走的底层动作，每个动作后与底层引擎比较局面（不比时间线），独立判定器读原版局面判定。通关即止；`endless_loss` 继续到游戏结束，只作证据。

三层都对才算通过。驱动在能出牌时出得分最高的一手，否则依次优先选盲注、离开商店、跳过卡包、结算，再否则取第一个动作。游戏自己的 `won` 标志照记，不用于判定：原版输给最终 Boss 时它同样为真。报告写到 `fixtures-report.json` 与 `fixtures-report.txt`，各夹具的历史与原版局面写到 `games/<名>/`，供真实客户端重放。

## 真实客户端冒烟

真实客户端是装了 Lovely、Steamodded 和 BalatroBot 的游戏，不是原版。它经分叉的桥（`antezero_bridge`）与同一提交的伴随模组驱动：每个动作走伴随模组的 `az_act`，执行方式与无界面原版相同，导出的局面也是同一格式。

- `smoke` 按计划 `client-smoke-v1` 在原版上打 15 副牌组各 2 局（金注，种子按标签取训练桶），驱动是分叉的随机测试策略，不注入，历史和逐步局面写到 `games/`。
- `parity/client/replay.py` 在客户端上按同样的起始和动作重放 `smoke` 或 `fixtures-run` 的各局，写下逐步局面。
- `client-report` 逐步比较两侧的规范局面（与准入对拍比较的字段相同），两侧各用独立判定器判定，并记录游戏的 `won` 标志。差异按字段模式（路径中的位置号写作 `#`，如 `deck.#.added`）汇总到全部局和每一局。

工具只报告差异，不替人定性。每个差异模式对照 Jackdaw 的偏差目录（它覆盖同一套模组版本）归为已解释或未解释；未解释的再定位到桥、模组或规则，只有规则问题进入实质偏差流程。

Steamodded 有自己的存档格式（卡区、卡牌能力和若干运行字段是原版存档里没有的），继续不了原版存档，所以客户端不载入原版夹具，而是按 `fixtures.json` 里的同一配方自己做：同样的种子、牌组和注，同样加入 Mr. Bones，同样用 `JM_EDIT` 编辑游戏写出的存档，再按继续存档的方式载入。`client-fixture.json` 记录这份存档文本的 SHA-256，以及它的编辑（路径、原值、新值）是否与原版夹具完全相同；不同即判夹具不通过。

重放只执行记录的动作，客户端的种子和牌序不会交给任何智能体。客户端跑在自己的 `APPDATA` 副本上，不读写玩家的档案和存档。

## 命令

```text
jimbomind-parity admission --out DIR --wheel PATH [--per-deck 100] [--workers 8] [--max-steps 3000]
                           [--inject-rate 0.15] [--resamples 2] [--only ID ...]
jimbomind-parity report --out DIR
jimbomind-parity diagnose --run RUN_DIR [--json]
jimbomind-parity fixtures-build --out DIR
jimbomind-parity fixtures-run --fixtures DIR --out DIR --wheel PATH
jimbomind-parity smoke --out DIR [--per-deck 2] [--max-steps 3000]
jimbomind-parity client-report --run RUN_DIR
jimbomind-parity version [--wheel PATH]
python parity/client/replay.py --run RUN_DIR --game GAME_DIR --appdata APPDATA_DIR --mod-src MOD_DIR [--only ID ...]
```

- `admission`：按计划把未记录的局分给 `--workers` 个子进程，每局一行追加到 `games-<k>.jsonl` 并同步到磁盘，最后写出 `report.json` 与 `report.txt`。`--wheel` 是被测模拟器的 wheel，必须给出。中断后对同一目录重跑即续跑，只补没有记录的局；设置、模拟器（提交与 wheel 的 SHA-256）、原版游戏文件或工具提交不同时拒绝运行。工作进程崩溃时，崩溃所在的局从头重放，同一局崩溃 3 次即记为环境故障；每次崩溃都计入按类别的故障统计（`worker_crash`）。`meta.json` 记下计划、设置、工具构建（可执行文件的 SHA-256、构建所用的 JimboMind 提交和编译器）、模拟器提交与 wheel 的 SHA-256，以及 `lua51.dll` 和游戏脚本的哈希。动作上限按底层动作（底层引擎一半）或封装层步数（封装层一半）计。
- `report`：重新汇总已有记录。
- `diagnose`：在 `jimbomind eval` 的运行目录上统计封装层诊断（代理）。逐局按记录的评测设置在封装层上重放，不论结局：智能体或环境故障结束的局重放到故障为止，按结局列出记录数。记录的模拟器提交必须与工具编译时的提交相同。
- `fixtures-build`、`fixtures-run`：做出残局夹具、在三层上检查（见上）。`fixtures-run` 的 `--wheel` 同 `admission`，只用来标识被测模拟器。
- `smoke`：按冒烟计划在原版上对局。中断后对同一目录重跑即续跑，设置不同时拒绝运行；原版出错的局从头重打，最多 3 次。
- `client-report`：比较 `smoke` 或 `fixtures-run` 运行目录里两侧的局面，写出 `client-report.json` 与 `client-report.txt`。全部局重放完整、局面逐步相同、两侧判定一致（夹具还须符合预期）才算通过。
- `replay.py`：在 Windows 上用装好桥的 Python 运行，客户端的准备见[安装与更新](install.md#真实客户端)。已完整重放的局不再重放，未完成的从头重放；游戏或桥出错时重启游戏，同一局最多试 3 次。`client-meta.json` 记下桥、BalatroBot、Lovely、各模组目录和游戏文件的哈希。
- `version`：输出构建与游戏文件的标识，并试载无界面原版。

`admission`、`fixtures-build`、`fixtures-run`、`smoke` 和 `version` 需要 Windows 和游戏文件；`report`、`diagnose`、`client-report` 在任何平台都能运行。构建与游戏文件的准备见[安装与更新](install.md#原版对拍工具)。

报告的耗时：`vanilla_game_s` 只计原版执行开局、动作和注入的时间（即无界面原版的单局耗时），不含读取合法动作和模拟器侧的检查；`wall_s` 为整局墙钟。
